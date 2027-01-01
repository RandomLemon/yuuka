//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip/opinfo"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestAttentionProjectionEpiloguePlan pins the ABI 40 fused attention
// projection plan marshalling: flags, head layout fields, buffer slots and
// offsets, and the client-side shape and mode rejections.
func TestAttentionProjectionEpiloguePlan(t *testing.T) {
	dev := openTestDevice(t)
	const nIn, nOut, rows = int64(256), int64(512), int64(128)
	const headDim, rotDim = int64(256), int64(64)
	const blockSize, capacity = int(16), int64(512)
	rowBytes, err := tensor.Q8_0.RowBytes(nIn)
	mustHIP(t, err)
	weight := testBuffer(t, dev, int(rowBytes*uint64(nOut)))
	activation := testBuffer(t, dev, int(rows*nIn*2))
	output := testBuffer(t, dev, int(16+rows*nOut*4))
	norm := testBuffer(t, dev, int(headDim*4))
	tableBytes, err := KVRowBytes(tensor.F16, nOut)
	mustHIP(t, err)
	blocks := (capacity + int64(blockSize) - 1) / int64(blockSize)
	poolBytes := blocks * int64(blockSize) * int64(tableBytes)
	pool := testBuffer(t, dev, int(poolBytes))
	table := testBuffer(t, dev, int(blocks*4))
	shortPool := testBuffer(t, dev, int(poolBytes-1))

	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	base := AttentionProjectionArgs{
		Weight: weight, Activation: activation, Output: output,
		NIn: nIn, NOut: nOut, Rows: rows, DType: tensor.Q8_0,
		Mode: AttentionProjectionNormRope, NormWeight: norm,
		HeadDim: headDim, HeadStride: 2 * headDim, RotDim: rotDim,
		Epsilon: 1e-6, RoPEBase: 1e7,
	}
	query := base
	query.OutputOff = 16
	if err := plan.AddGemmF16AttnAt(query); err != nil {
		t.Fatal(err)
	}
	key := base
	key.Mode = AttentionProjectionKey
	key.Output = pool
	key.OutputOff = 0
	key.Table = table
	key.HeadStride = headDim
	key.BlockSize = blockSize
	key.Capacity = capacity
	key.PoolDType = tensor.F16
	if err := plan.AddGemmF16AttnAt(key); err != nil {
		t.Fatal(err)
	}
	value := base
	value.Mode = AttentionProjectionValue
	value.Output = pool
	value.OutputOff = 0
	value.Table = table
	value.NormWeight = nil
	value.HeadDim, value.HeadStride, value.RotDim = 0, 0, 0
	value.BlockSize = blockSize
	value.Capacity = capacity
	value.PoolDType = tensor.F16
	if err := plan.AddGemmF16AttnAt(value); err != nil {
		t.Fatal(err)
	}

	rejects := map[string]AttentionProjectionArgs{
		"short rows": func() AttentionProjectionArgs {
			a := base
			a.Rows = 127
			return a
		}(),
		"unaligned input": func() AttentionProjectionArgs {
			a := base
			a.NIn = 200
			return a
		}(),
		"unaligned output": func() AttentionProjectionArgs {
			a := base
			a.NOut = 384
			return a
		}(),
		"wide rotation": func() AttentionProjectionArgs {
			a := base
			a.RotDim = 128
			return a
		}(),
		"bad head width": func() AttentionProjectionArgs {
			a := base
			a.HeadDim = 192
			return a
		}(),
		"query with table": func() AttentionProjectionArgs {
			a := base
			a.Table = table
			return a
		}(),
		"missing norm weights": func() AttentionProjectionArgs {
			a := base
			a.NormWeight = nil
			return a
		}(),
		"misaligned output": func() AttentionProjectionArgs {
			a := base
			a.OutputOff = 4
			return a
		}(),
		"key missing table": func() AttentionProjectionArgs {
			a := key
			a.Table = nil
			return a
		}(),
		"key short pool": func() AttentionProjectionArgs {
			a := key
			a.Output = shortPool
			return a
		}(),
		"key capacity below rows": func() AttentionProjectionArgs {
			a := key
			a.Capacity = rows - 1
			return a
		}(),
		"key bad pool dtype": func() AttentionProjectionArgs {
			a := key
			a.PoolDType = tensor.BF16
			return a
		}(),
		"value with norm weights": func() AttentionProjectionArgs {
			a := value
			a.NormWeight = norm
			return a
		}(),
		"value with head layout": func() AttentionProjectionArgs {
			a := value
			a.HeadDim = headDim
			return a
		}(),
		"unknown mode": func() AttentionProjectionArgs {
			a := base
			a.Mode = AttentionProjectionMode(99)
			return a
		}(),
	}
	for name, args := range rejects {
		t.Run(name, func(t *testing.T) {
			if err := plan.AddGemmF16AttnAt(args); err == nil {
				t.Fatalf("invalid attention projection %q was accepted", name)
			}
		})
	}

	ops := plan.Ops()
	if len(ops) != 3 {
		t.Fatalf("plan holds %d operations, want 3", len(ops))
	}
	attnFlags := GemmFlagAttnNormRope | GemmFlagAttnKVStore
	if ops[0].Code != opinfo.OpGemm || ops[0].Flags&attnFlags != GemmFlagAttnNormRope ||
		ops[0].N[3] != headDim || ops[0].N[4] != 2*headDim || ops[0].N[5] != rotDim ||
		ops[0].U[2] != 0 || ops[0].U[3] != 0 ||
		ops[0].Slots[2] != output.ID() || ops[0].Offsets[2] != 16 ||
		ops[0].Slots[3] != norm.ID() || ops[0].Offsets[3] != 0 {
		t.Fatalf("unexpected query attention op: %+v", ops[0])
	}
	if ops[1].Code != opinfo.OpGemm || ops[1].Flags&attnFlags != attnFlags ||
		ops[1].N[3] != headDim || ops[1].N[4] != rotDim || ops[1].N[5] != int64(blockSize) ||
		ops[1].U[2] != uint32(capacity) || ops[1].U[3] != uint32(tensor.F16) ||
		ops[1].Slots[2] != pool.ID() || ops[1].Slots[3] != table.ID() ||
		ops[1].Slots[4] != norm.ID() {
		t.Fatalf("unexpected key attention op: %+v", ops[1])
	}
	if ops[2].Code != opinfo.OpGemm || ops[2].Flags&attnFlags != GemmFlagAttnKVStore ||
		ops[2].N[3] != 0 || ops[2].N[4] != 0 || ops[2].N[5] != int64(blockSize) ||
		ops[2].U[2] != uint32(capacity) || ops[2].U[3] != uint32(tensor.F16) ||
		ops[2].Slots[2] != pool.ID() || ops[2].Slots[3] != table.ID() ||
		ops[2].Slots[4] != 0 {
		t.Fatalf("unexpected value attention op: %+v", ops[2])
	}
}
