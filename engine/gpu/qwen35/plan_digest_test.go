//go:build hip && linux

package qwen35

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
	"github.com/yuuka-ai/yuuka/gguf"
	modelqwen35 "github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

// TestPlanDigestGolden pins the exact op-record digest of the qwen35 tiny
// model's decode, last-logit prefill, and all-logits prefill plans across a
// fixed row matrix. The digest covers code, flags, route, canonical buffer
// slots, offsets, n[], u[], f[], and parallel ranges. Update the checked-in
// golden only for a deliberate plan change with
// YUUKA_TEST_UPDATE_PLAN_DIGEST=1.
func TestPlanDigestGolden(t *testing.T) {
	qwen35RequireHIP(t)
	path := filepath.Join(t.TempDir(), "tiny-modelqwen35.gguf")
	qwen35OK(t, fixture.WriteTinyQwen35(path))
	reader, err := gguf.Open(path)
	qwen35OK(t, err)
	t.Cleanup(func() { _ = reader.Close() })
	model, err := modelqwen35.Load(reader)
	qwen35OK(t, err)

	rt, err := New(model, 128)
	qwen35OK(t, err)
	t.Cleanup(func() { _ = rt.Close() })
	s := rt.session

	digests := map[string]string{}
	record := func(label string, plan *hip.Plan) {
		if plan != nil {
			digests[label] = gputest.PlanDigestHash(plan)
		}
	}
	record("qwen35/decode", s.plan)
	if s.tracePlan != nil {
		record("qwen35/trace", s.tracePlan)
	}
	tokens := make([]int32, 128)
	for i := range tokens {
		tokens[i] = int32(i%31 + 1)
	}
	for _, rows := range []int{2, 4, 8, 16, 32, 64, 128} {
		qwen35OK(t, rt.SetPrefillChunk(rows))
		qwen35OK(t, rt.Reset())
		_, err := rt.Forward(tokens[:rows])
		qwen35OK(t, err)
		s.plans.Range(func(key prefillPlanKey, plan *hip.Plan) {
			record(fmt.Sprintf("qwen35/rows=%d/prefill/%+v", rows, key), plan)
		})
		if rows <= maxSpecDraft {
			qwen35OK(t, rt.Reset())
			_, err := rt.PrefillLogits(tokens[:rows])
			qwen35OK(t, err)
			s.plans.Range(func(key prefillPlanKey, plan *hip.Plan) {
				record(fmt.Sprintf("qwen35/rows=%d/prefill/%+v", rows, key), plan)
			})
		}
	}

	names := make([]string, 0, len(digests))
	for name := range digests {
		names = append(names, name)
	}
	sort.Strings(names)
	if len(names) == 0 {
		t.Fatal("no qwen35 plans were recorded")
	}
	var out strings.Builder
	for _, name := range names {
		fmt.Fprintf(&out, "%s %s\n", name, digests[name])
	}
	goldenPath := filepath.Join("testdata", "plan_digest.golden")
	if os.Getenv("YUUKA_TEST_UPDATE_PLAN_DIGEST") == "1" {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(goldenPath, []byte(out.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read %s: %v (run with YUUKA_TEST_UPDATE_PLAN_DIGEST=1 to create it)", goldenPath, err)
	}
	if got, wantText := out.String(), string(want); got != wantText {
		t.Fatalf("qwen35 plan digest changed:\n--- want ---\n%s--- got ---\n%s", wantText, got)
	}
}
