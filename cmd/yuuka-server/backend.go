package main

import (
	"fmt"
	servicpu "github.com/yuuka-ai/yuuka/serving/cpu"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/serving"
)

type loadedServerModel struct {
	arch              string
	contextLength     int
	vocabSize         int
	defaultStopTokens []int32
	qwen35            *qwen35.Model
	qwen4             *qwen4exp.Model
}

func loadServerModel(reader *gguf.Reader) (*loadedServerModel, error) {
	arch, err := reader.String("general.architecture")
	if err != nil {
		return nil, err
	}
	switch arch {
	case qwen35.Architecture, qwen35.MoEArchitecture:
		model, err := qwen35.Load(reader)
		if err != nil {
			return nil, err
		}
		return &loadedServerModel{
			arch: arch, contextLength: model.Config.ContextLength,
			vocabSize: model.Config.VocabSize, qwen35: model,
		}, nil
	case qwen4exp.Architecture:
		model, err := qwen4exp.Load(reader)
		if err != nil {
			return nil, err
		}
		return &loadedServerModel{
			arch: arch, contextLength: int(model.Config.ContextLength),
			vocabSize: int(model.Config.VocabSize), qwen4: model,
			defaultStopTokens: []int32{int32(model.Config.PLE.EOSTokenID)},
		}, nil
	default:
		return nil, fmt.Errorf("server: unsupported model architecture %q", arch)
	}
}

// newBackend selects the CPU or HIP serving backend for the loaded model.
func newBackend(reader *gguf.Reader, model *loadedServerModel, cfg backendConfig) (serving.Backend, error) {
	switch cfg.Backend {
	case "cpu":
		if model.qwen4 != nil {
			return servicpu.NewQwen4ExpBackendWithFormat(model.qwen4, cfg.ModelKey, cfg.Blocks, cfg.BlockSize, cfg.KVFormat)
		}
		return servicpu.NewQwen35BackendWithFormat(model.qwen35, cfg.ModelKey, cfg.Blocks, cfg.BlockSize, cfg.KVFormat)
	case "hip":
		return newHIPBackend(reader, model, cfg)
	default:
		return nil, fmt.Errorf("unknown backend %q", cfg.Backend)
	}
}
