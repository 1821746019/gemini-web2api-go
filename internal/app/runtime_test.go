package app

import (
	"net/http/httptest"
	"strings"
	"testing"
)

// request_timeout_sec 上限 1200（#83）：长思考 + 长输出的 Carbon 请求能跑过 600 秒，
// 总超时不会被持续输出重置。卡住的请求另有 stream_idle_timeout_sec 兜底。
func TestRequestTimeoutBounds(t *testing.T) {
	saved := cfg
	t.Cleanup(func() { cfg = saved; initRuntimeConfig() })
	cfg = defaultConfig()
	cfg.DBPath = saved.DBPath // 别让 kvGet 去开真实的 ./data 库
	initRuntimeConfig()
	for _, tc := range []struct {
		v  int
		ok bool
	}{{4, false}, {5, true}, {600, true}, {1200, true}, {1201, false}} {
		c := rtCfg()
		c.RequestTimeout = tc.v
		if err := validateRuntimeConfig(c); (err == nil) != tc.ok {
			t.Errorf("request_timeout_sec=%d: err=%v, want ok=%v", tc.v, err, tc.ok)
		}
	}
}

func TestThoughtsTokenMultiplierBounds(t *testing.T) {
	saved := cfg
	t.Cleanup(func() { cfg = saved; initRuntimeConfig() })
	cfg = defaultConfig()
	cfg.DBPath = saved.DBPath
	initRuntimeConfig()
	if got := rtCfg().ThoughtsTokenMultiplier; got != 3 {
		t.Fatalf("default ThoughtsTokenMultiplier=%d, want 3", got)
	}
	if got := rtCfg().TaskThoughtsTokenMultiplier; got != 10 {
		t.Fatalf("default TaskThoughtsTokenMultiplier=%d, want 10", got)
	}
	for _, tc := range []struct {
		v  int
		ok bool
	}{{0, false}, {1, true}, {3, true}, {10, true}, {100, true}, {101, false}} {
		c := rtCfg()
		c.ThoughtsTokenMultiplier = tc.v
		if err := validateRuntimeConfig(c); (err == nil) != tc.ok {
			t.Errorf("thoughts_token_multiplier=%d: err=%v, want ok=%v", tc.v, err, tc.ok)
		}
		c2 := rtCfg()
		c2.TaskThoughtsTokenMultiplier = tc.v
		if err := validateRuntimeConfig(c2); (err == nil) != tc.ok {
			t.Errorf("task_thoughts_token_multiplier=%d: err=%v, want ok=%v", tc.v, err, tc.ok)
		}
	}
}

func TestAdminConfigPutPartialPayloadPreservesExistingFields(t *testing.T) {
	saved := cfg
	t.Cleanup(func() { cfg = saved; initRuntimeConfig() })
	cfg = defaultConfig()
	cfg.DBPath = saved.DBPath
	initRuntimeConfig()

	w := httptest.NewRecorder()
	req := httptest.NewRequest("PUT", "/admin/api/config", strings.NewReader(`{"retry_attempts":5}`))
	handleAdminConfig(w, req)
	if w.Code != 200 {
		t.Fatalf("partial PUT failed: %d %s", w.Code, w.Body.String())
	}
	got := rtCfg()
	if got.RetryAttempts != 5 || !got.MultiTurn || !got.AutoDeleteConversation ||
		got.ThoughtsTokenMultiplier != 3 || got.TaskThoughtsTokenMultiplier != 10 || got.RotateIntervalMin != 20 {
		t.Fatalf("partial PUT wiped existing defaults: %+v", got)
	}
}
