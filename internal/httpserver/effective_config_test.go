package httpserver

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func TestEffectiveConfigHealthAndMetrics(t *testing.T) {
	s := newTestServer(t)
	httpServer := httptest.NewServer(testMux(s))
	defer httpServer.Close()

	resp, err := http.Get(httpServer.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	var health map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&health); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	ec, ok := health["effective_config"].(map[string]any)
	if !ok {
		t.Fatalf("healthz effective_config missing or wrong type: %T", health["effective_config"])
	}
	if ec["engine_backend"] != "cpu" || ec["server_backend"] != "cpu" {
		t.Fatalf("effective_config engine/server backend = %v / %v, want cpu", ec["engine_backend"], ec["server_backend"])
	}
	if ec["kv_format"] != qwen35.KVF16.DType().String() {
		t.Fatalf("effective_config kv_format = %v", ec["kv_format"])
	}
	if ec["graph"] != false || ec["configured_graph"] != false {
		t.Fatalf("graph flags unexpected: %v", ec)
	}
	if ec["context_size"] != float64(128) || ec["max_active"] != float64(2) {
		t.Fatalf("effective_config limits mismatch: %+v", ec)
	}

	mresp, err := http.Get(httpServer.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	mdata, _ := io.ReadAll(mresp.Body)
	mresp.Body.Close()
	ms := string(mdata)
	if !strings.Contains(ms, `yuuka_effective_config_info{backend="cpu",graph="false",kv_format="F16",prefill_mode="default"} 1`) {
		t.Fatalf("metrics missing yuuka_effective_config_info gauge:\n%.400s", ms)
	}
}
