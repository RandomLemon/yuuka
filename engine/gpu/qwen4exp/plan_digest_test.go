//go:build hip && linux

package qwen4exp

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine/gpu/internal/gputest"
)

// TestQwen4PlanDigestGolden pins the exact op-record digest of the qwen4exp
// tiny model's decode, last-logit prefill, and all-logits prefill plans across
// a fixed row matrix. The digest covers code, flags, route, canonical buffer
// slots, offsets, n[], u[], f[], and parallel ranges. Update the checked-in
// golden only for a deliberate plan change with
// YUUKA_TEST_UPDATE_PLAN_DIGEST=1.
func TestQwen4PlanDigestGolden(t *testing.T) {
	qwen4RequireHIP(t)
	_, model := qwen4Fixture(t)

	rt, err := NewQwen4Runtime(model, 128)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, rt.Close()) })
	s := rt.session

	digests := map[string]string{}
	record := func(label string, plan *hip.Plan) {
		if plan != nil {
			digests[label] = gputest.PlanDigestHash(plan)
		}
	}
	record("qwen4exp/decode", s.plan)
	if s.tracePlan != nil {
		record("qwen4exp/trace", s.tracePlan)
	}
	tokens := qwen4Tokens(128)
	for _, rows := range []int{2, 4, 8, 16, 32, 64, 128} {
		qwen4OK(t, rt.SetPrefillChunk(rows))
		qwen4OK(t, rt.Reset())
		_, err := rt.Forward(tokens[:rows])
		qwen4OK(t, err)
		s.plans.Production().Range(func(key prefillPlanKey, plan *hip.Plan) {
			record(fmt.Sprintf("qwen4exp/rows=%d/prefill/%+v", rows, key), plan)
		})
		if rows <= maxSpecDraft {
			qwen4OK(t, rt.Reset())
			_, err := rt.PrefillLogits(tokens[:rows])
			qwen4OK(t, err)
			s.plans.Production().Range(func(key prefillPlanKey, plan *hip.Plan) {
				record(fmt.Sprintf("qwen4exp/rows=%d/prefill/%+v", rows, key), plan)
			})
		}
	}

	names := make([]string, 0, len(digests))
	for name := range digests {
		names = append(names, name)
	}
	sort.Strings(names)
	if len(names) == 0 {
		t.Fatal("no qwen4exp plans were recorded")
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
		t.Fatalf("qwen4exp plan digest changed:\n--- want ---\n%s--- got ---\n%s", wantText, got)
	}
}
