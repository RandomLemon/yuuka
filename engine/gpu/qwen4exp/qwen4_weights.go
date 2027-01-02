//go:build hip && linux

package qwen4exp

import (
	"errors"
	"fmt"
	"math"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/core"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tensor/quant"
)

// uploadWeights copies packed bytes through bounded, reusable staging. Large
// file-backed hipMemcpy inputs can spend minutes pinning mapped pages on UMA.
// The synchronous host copy transfers only the reusable host chunk to HIP.
// When ReencodePrefillQ8 is enabled it also uploads the Q8_0 prefill copies
// and keeps the original packed weights resident for decode.
func (m *Qwen4Model) uploadWeights(weights []qwen4WeightSpec, largestUpload int) (err error) {
	uploader, err := core.NewUploader(m.device, m.stream, qwen4UploadChunk, largestUpload)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, uploader.Close()) }()
	host, stage := uploader.Host(), uploader.Stage()
	for _, w := range weights {
		buf, err := m.device.Alloc(w.bytes())
		if err != nil {
			return fmt.Errorf("gpu: allocate %s: %w", w.name, err)
		}
		m.all = append(m.all, buf)
		if w.packed == nil {
			err = m.device.UploadFloats(buf, w.floats)
		} else {
			err = uploader.Upload(buf, w.packed)
		}
		if err != nil {
			return fmt.Errorf("gpu: upload %s: %w", w.name, err)
		}
		m.weights[w.name] = weight{buf: buf, dtype: w.dtype}
	}
	if m.opts.PackedHCDown {
		m.packedHCDown = make(map[string]*hip.Buffer)
		// Keep the original weight upload order and reuse its bounded host stage.
		for _, w := range weights {
			if !w.packHCDown {
				continue
			}
			dst := host[:len(w.packed)]
			packHCDownWeights(dst, w.packed, w.cols, w.rows)
			buf, err := m.device.Alloc(w.bytes())
			if err != nil {
				return fmt.Errorf("gpu: allocate packed HC down %s: %w", w.name, err)
			}
			m.all = append(m.all, buf)
			if err := m.device.Upload(buf, dst); err != nil {
				return fmt.Errorf("gpu: upload packed HC down %s: %w", w.name, err)
			}
			m.packedHCDown[w.name] = buf
		}
	}
	if m.opts.ReencodePrefillQ8 {
		m.prefillWeights = make(map[string]weight)
		for _, w := range weights {
			if !w.reencode {
				continue
			}
			buf, err := m.uploadReencodedQ8(w, stage, host)
			if err != nil {
				return fmt.Errorf("gpu: re-encode %s: %w", w.name, err)
			}
			m.prefillWeights[w.name] = weight{buf: buf, dtype: tensor.Q8_0}
		}
	}
	return nil
}

// packHCDownWeights interleaves the two 16-byte K spans of each fragment
// across 64 output channels. Both slices are disjoint and contain one BF16
// tensor with nIn input columns and nOut output rows.
func packHCDownWeights(dst, src []byte, nIn, nOut int64) {
	const channels, spanBytes = int64(64), int64(16)
	offset := int64(0)
	for n0 := int64(0); n0 < nOut; n0 += channels {
		for k := int64(0); k < 2*nIn; k += 2 * spanBytes {
			for half := int64(0); half < 2; half++ {
				for n := n0; n < n0+channels; n++ {
					pos := n*2*nIn + k + half*spanBytes
					copy(dst[offset:offset+spanBytes], src[pos:pos+spanBytes])
					offset += spanBytes
				}
			}
		}
	}
}

// uploadReencodedQ8 converts one packed matrix row by row through the CPU
// reference decoder and quantizer into a resident Q8_0 device buffer. Rows are
// bounded by the reusable upload host chunk so large tensors never create a
// second host copy of the whole matrix.
func (m *Qwen4Model) uploadReencodedQ8(w qwen4WeightSpec, stage *hip.Buffer, host []byte) (*hip.Buffer, error) {
	totalBytes, q8RowBytes, rows, err := w.q8ReencodeGeometry()
	if err != nil {
		return nil, err
	}
	srcRowBytes, err := w.dtype.RowBytes(w.cols)
	if err != nil {
		return nil, err
	}
	if uint64(len(w.packed)) != srcRowBytes*uint64(rows) {
		return nil, fmt.Errorf("packed bytes %d do not match %d rows of %d bytes",
			len(w.packed), rows, srcRowBytes)
	}
	buf, err := m.device.Alloc(totalBytes)
	if err != nil {
		return nil, err
	}
	m.all = append(m.all, buf)
	rowF32 := make([]float32, w.cols)
	chunkRows := len(host) / int(q8RowBytes)
	if chunkRows <= 0 {
		return nil, fmt.Errorf("upload staging of %d bytes cannot hold one %d-byte Q8_0 row",
			len(host), q8RowBytes)
	}
	if int64(chunkRows) > rows {
		chunkRows = int(rows)
	}
	for row := int64(0); row < rows; {
		n := min(int64(chunkRows), rows-row)
		dst := host[:int(n)*int(q8RowBytes)]
		for i := int64(0); i < n; i++ {
			srcOff := uint64(row+i) * srcRowBytes
			if err := quant.DequantizeRow(rowF32, w.dtype, w.packed[srcOff:srcOff+srcRowBytes]); err != nil {
				return nil, fmt.Errorf("row %d: %w", row+i, err)
			}
			rowDst := dst[int(i)*int(q8RowBytes) : int(i+1)*int(q8RowBytes)]
			if err := quant.QuantizeQ8_0Row(rowDst, rowF32); err != nil {
				return nil, fmt.Errorf("row %d: %w", row+i, err)
			}
		}
		if totalBytes <= uint64(len(host)) {
			if err := m.device.Upload(buf, dst); err != nil {
				return nil, err
			}
		} else {
			if stage == nil {
				return nil, errors.New("upload staging buffer is missing")
			}
			if err := m.device.Upload(stage, dst); err != nil {
				return nil, fmt.Errorf("stage row %d: %w", row, err)
			}
			off := uint64(row) * q8RowBytes
			if err := m.device.CopyBuffer(m.stream, buf, off, stage, 0, uint64(len(dst)), nil); err != nil {
				return nil, fmt.Errorf("copy row %d: %w", row, errors.Join(err, m.stream.Synchronize()))
			}
			if err := m.stream.Synchronize(); err != nil {
				return nil, fmt.Errorf("complete copy row %d: %w", row, err)
			}
		}
		row += n
	}
	return buf, nil
}

// prefillWeight returns the resident Q8_0 re-encoded weight for prefill when
// ReencodePrefillQ8 produced one, and the original weight otherwise.
func (m *Qwen4Model) prefillWeight(name string) weight {
	if w, ok := m.prefillWeights[name]; ok {
		return w
	}
	return m.weights[name]
}

func selectQwen4PackedHCDown(opts Qwen4ExpOptions, chunk int, native bool, packedBytes uint64) (uint64, error) {
	if opts.DisablePackedHCDown {
		return 0, nil
	}
	var requirement string
	switch {
	case packedBytes == 0:
		requirement = "eligible BF16 HC down and up weights and BF16 prefill scratch"
	case chunk < qwen4HCFusionMinRows:
		requirement = "a prefill capacity of at least 32 rows"
	case !native:
		requirement = "a native gfx1151 build and device"
	default:
		return packedBytes, nil
	}
	if opts.PackedHCDown {
		return 0, fmt.Errorf("gpu: packed HC down requires %s", requirement)
	}
	return 0, nil
}

// admitQwen4Load selects the resident footprint before any device allocations.
// The upload span contributes to admission and is released before model open
// returns. The packed HC-down copy is optional unless required; the prefill
// re-encode copy is required when requested so an opted-in model never opens
// without its declared prefill layout.
func admitQwen4Load(u Qwen4MemoryUsage, packedBytes, reencodeBytes, uploadBytes, available, deviceTotal uint64,
	requirePacked, requireReencode bool) (Qwen4MemoryUsage, error) {
	if uploadBytes > math.MaxUint64-u.TotalDeviceBytes {
		return Qwen4MemoryUsage{}, fmt.Errorf("gpu: qwen4exp upload memory budget overflows")
	}
	admission := u
	admission.TotalDeviceBytes += uploadBytes
	admission.ActivationBytes += uploadBytes
	budget := func(usePacked, useReencode bool) (Qwen4MemoryUsage, error) {
		candidate := admission
		if usePacked {
			if packedBytes > math.MaxUint64-candidate.TotalDeviceBytes {
				return Qwen4MemoryUsage{}, fmt.Errorf("gpu: qwen4exp packed HC down memory budget overflows")
			}
			candidate.PackedHCDownBytes = packedBytes
			candidate.TotalDeviceBytes += packedBytes
		}
		if useReencode {
			if reencodeBytes > math.MaxUint64-candidate.TotalDeviceBytes {
				return Qwen4MemoryUsage{}, fmt.Errorf("gpu: qwen4exp prefill re-encode memory budget overflows")
			}
			candidate.PrefillReencodeBytes = reencodeBytes
			candidate.TotalDeviceBytes += reencodeBytes
		}
		if err := admitQwen4Memory(candidate, available, deviceTotal); err != nil {
			return Qwen4MemoryUsage{}, err
		}
		return candidate, nil
	}
	accept := func(candidate Qwen4MemoryUsage) (Qwen4MemoryUsage, error) {
		u.PackedHCDownBytes = candidate.PackedHCDownBytes
		u.PrefillReencodeBytes = candidate.PrefillReencodeBytes
		u.TotalDeviceBytes += candidate.PackedHCDownBytes + candidate.PrefillReencodeBytes
		return u, nil
	}
	usePacked := packedBytes != 0
	useReencode := reencodeBytes != 0
	candidate, err := budget(usePacked, useReencode)
	if err == nil {
		return accept(candidate)
	}
	if useReencode && !requireReencode {
		useReencode = false
		if candidate, err = budget(usePacked, useReencode); err == nil {
			return accept(candidate)
		}
	}
	if usePacked && !requirePacked {
		usePacked = false
		if candidate, err = budget(usePacked, useReencode); err == nil {
			return accept(candidate)
		}
	}
	return Qwen4MemoryUsage{}, err
}

func admitQwen4Memory(u Qwen4MemoryUsage, available, deviceTotal uint64) error {
	// The policy is the shared one; only the breakdown of the rejected
	// footprint is qwen4exp's.
	if f := core.CheckFootprint(u.TotalDeviceBytes, available, deviceTotal); !f.Fits {
		return fmt.Errorf("gpu: qwen4exp UMA admission denied: backbone=%d packed_hc_down=%d prefill_reencode=%d kv=%d indexer=%d act=%d prefill=%d total=%d available=%d reserve=%d device_total=%d bytes",
			u.BackboneDeviceBytes, u.PackedHCDownBytes, u.PrefillReencodeBytes, u.KVPoolBytes, u.IndexerPoolBytes, u.ActivationBytes,
			u.PrefillBytes, f.Total, f.Available, f.Reserve, f.DeviceTotal)
	}
	return nil
}

func (m *Qwen4Model) activationSpecs() []core.BufferSpec {
	a, c, w := &m.act, m.config, m.width
	var out []core.BufferSpec
	floats := func(dst **hip.Buffer, count int64) {
		out = append(out, core.BufferSpec{Target: dst, Bytes: uint64(count) * 4})
	}
	for _, dst := range []**hip.Buffer{&a.residual, &a.hcNorm, &a.hcGate} {
		floats(dst, w.hc)
	}
	floats(&a.hcLowRank, c.HCLowRank)
	floats(&a.hcInject, c.HCCount)
	floats(&a.subIn, c.HiddenSize)
	floats(&a.subOut, c.HiddenSize)
	if len(c.PLE.Layers) != 0 {
		out = append(out, core.BufferSpec{Target: &a.pleStaged, Bytes: uint64(c.PLE.HeadCount) * m.pleRowBytes})
		floats(&a.pleEmb, c.HiddenSize)
		floats(&a.pleValue, c.HiddenSize)
		for _, dst := range []**hip.Buffer{&a.pleKey, &a.pleQuery, &a.pleGated, &a.pleNormConv} {
			floats(dst, w.hc)
		}
	}
	var hasGDN bool
	var maxBudget, maxBlocks int64
	for _, ratio := range c.AllRatios() {
		if ratio == 0 {
			hasGDN = true
		} else {
			maxBudget = max(maxBudget, c.IndexerTopK/ratio)
			maxBlocks = max(maxBlocks, int64(m.blocks*m.blockSize)/ratio)
		}
	}
	if hasGDN {
		floats(&a.qkv, w.conv)
		floats(&a.conv, w.conv)
		for _, dst := range []**hip.Buffer{&a.z, &a.gdn, &a.gdnNorm} {
			floats(dst, c.SSMInnerSize)
		}
		floats(&a.beta, c.SSMTimeStepRank)
		floats(&a.alpha, c.SSMTimeStepRank)
	}
	if maxBlocks > 0 {
		floats(&a.q, 2*w.query)
		floats(&a.k, w.kv)
		floats(&a.v, w.kv)
		floats(&a.attn, w.query)
		floats(&a.idxQ, w.indexer)
		floats(&a.idxK, c.IndexerHeadDim)
		floats(&a.idxSel, maxBudget)
		floats(&a.idxScores, maxBlocks)
		floats(&a.qsaSplit, int64(hip.QSADecodeSplits)*c.HeadCount*(c.HeadDim+2))
	}
	floats(&a.moeLogits, c.ExpertCount)
	floats(&a.moeIDs, c.ExpertUsedCount)
	floats(&a.moeWeights, c.ExpertUsedCount)
	floats(&a.moeAct, c.ExpertUsedCount*c.ExpertFFNSize)
	floats(&a.moeOut, c.ExpertUsedCount*c.HiddenSize)
	floats(&a.sharedGate, c.SharedFFNSize)
	floats(&a.sharedUp, c.SharedFFNSize)
	floats(&a.sharedOut, c.HiddenSize)
	floats(&a.logits, c.VocabSize)
	if c.MTPCompressRatio != 0 {
		floats(&a.mtpEmb, c.HiddenSize)
		floats(&a.mtpENorm, c.HiddenSize)
		floats(&a.mtpHNorm, w.hc)
		floats(&a.mtpConcat, 2*w.hc)
		floats(&a.hNextn, w.hc)
		floats(&a.hNextnOut, w.hc)
	}
	return out
}

func (m *Qwen4Model) poolSpecs() []core.BufferSpec {
	ratios := m.config.AllRatios()
	n := len(ratios)
	m.poolK, m.poolV, m.poolIdx = make([]*hip.Buffer, n), make([]*hip.Buffer, n), make([]*hip.Buffer, n)
	var out []core.BufferSpec
	rows := uint64(m.blocks * m.blockSize)
	for i, ratio := range ratios {
		if ratio > 0 {
			out = append(out,
				core.BufferSpec{Target: &m.poolK[i], Bytes: rows * m.kvRow},
				core.BufferSpec{Target: &m.poolV[i], Bytes: rows * m.kvRow},
				core.BufferSpec{Target: &m.poolIdx[i], Bytes: rows / uint64(ratio) * m.idxRow})
		}
	}
	return out
}

func (m *Qwen4Model) allocSpec(spec core.BufferSpec, zero bool) error {
	buf, err := m.device.Alloc(spec.Bytes)
	if err != nil {
		return err
	}
	*spec.Target = buf
	m.all = append(m.all, buf)
	if zero {
		return m.device.Memset(m.stream, buf, 0, buf.Bytes())
	}
	return nil
}
