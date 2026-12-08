//go:build hip && linux

package gpu

import "github.com/yuuka-ai/yuuka/backend/hip"

// bufferSpec names one transient allocation: target receives the buffer and
// bytes is the requested size. The model builders collect these lists so
// allocation and admission see the same table.
type bufferSpec struct {
	target **hip.Buffer
	bytes  uint64
}
