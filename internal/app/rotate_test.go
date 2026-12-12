package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// 哨兵必须是这串 JSPB，不能走 json.Marshal：后者会把 000 收成 0，服务端不认。
func TestRotate1PSIDTSBodyIsJSPBSentinel(t *testing.T) {
	const want = `[000,"-0000000000000000000"]`
	if rotate1PSIDTSBody != want {
		t.Fatalf("payload = %q，期望 %q", rotate1PSIDTSBody, want)
	}
	b, err := json.Marshal([]interface{}{0, "-0000000000000000000"})
	if err != nil {
		t.Fatal(err)
	}
	if string(b) == rotate1PSIDTSBody {
		t.Fatal("json.Marshal 的结果碰巧跟哨兵一样了，这个测试该改")
	}
}

func TestCookieSubsetKeepsOnlyNamed(t *testing.T) {
	in := "SID=a; __Secure-1PSID=psid; SAPISID=sap; __Secure-1PSIDTS=ts; NID=n"
	got := cookieSubset(in, []string{"__Secure-1PSID", "__Secure-1PSIDTS"})
	if got != "__Secure-1PSID=psid; __Secure-1PSIDTS=ts" {
		t.Fatalf("got %q", got)
	}
}

func TestCookieSubsetSkipsEmptyAndDup(t *testing.T) {
	in := "__Secure-1PSID=psid; __Secure-1PSIDTS=; __Secure-1PSID=other"
	got := cookieSubset(in, rotate1PSIDTSCookies)
	if got != "__Secure-1PSID=psid" {
		t.Fatalf("got %q", got)
	}
}

func TestCookieValue(t *testing.T) {
	in := "SID=a; __Secure-1PSID=psid==; SAPISID=sap"
	if got := cookieValue(in, "__Secure-1PSID"); got != "psid==" {
		t.Fatalf("got %q", got)
	}
	if got := cookieValue(in, "nope"); got != "" {
		t.Fatalf("missing should be empty, got %q", got)
	}
}

func TestMergeSetCookieRefreshes1PSIDTS(t *testing.T) {
	base := "SID=a; __Secure-1PSID=psid; __Secure-1PSIDTS=oldts; SAPISID=sap"
	got := mergeSetCookie(base, []string{
		"__Secure-1PSIDTS=newts; Domain=.google.com; Secure; HttpOnly",
		"__Secure-3PSIDTS=new3; Domain=.google.com; Secure; HttpOnly",
	})
	if !strings.Contains(got, "__Secure-1PSIDTS=newts") {
		t.Errorf("1PSIDTS 没刷新: %s", got)
	}
	if strings.Contains(got, "oldts") {
		t.Errorf("旧 1PSIDTS 还在: %s", got)
	}
	if !strings.Contains(got, "__Secure-3PSIDTS=new3") {
		t.Errorf("3PSIDTS 没追加: %s", got)
	}
	for _, want := range []string{"SID=a", "__Secure-1PSID=psid", "SAPISID=sap"} {
		if !strings.Contains(got, want) {
			t.Errorf("丢了 %q: %s", want, got)
		}
	}
}

func TestAllow1PSIDTSRotateThrottle(t *testing.T) {
	const id int64 = -42
	defer func() {
		psidtsMu.Lock()
		delete(psidtsLastAt, id)
		psidtsMu.Unlock()
	}()
	if ok, _ := allow1PSIDTSRotate(id); !ok {
		t.Fatal("第一次应该放行")
	}
	note1PSIDTSAttempt(id, nil)
	ok, wait := allow1PSIDTSRotate(id)
	if ok {
		t.Fatal("60s 内应拦截")
	}
	if wait <= 0 || wait > min1PSIDTSInterval {
		t.Fatalf("wait=%s", wait)
	}
}

func TestNote1PSIDTSAttemptSkipsNetworkError(t *testing.T) {
	const id int64 = -43
	defer func() {
		psidtsMu.Lock()
		delete(psidtsLastAt, id)
		psidtsMu.Unlock()
	}()
	note1PSIDTSAttempt(id, fmt.Errorf("dial tcp timeout"))
	if ok, _ := allow1PSIDTSRotate(id); !ok {
		t.Fatal("网络错误不该记节流")
	}
	note1PSIDTSAttempt(id, fmt.Errorf("RotateCookies 1PSIDTS 返回 HTTP 401（x）"))
	if ok, _ := allow1PSIDTSRotate(id); ok {
		t.Fatal("401 应该记节流")
	}
}

func TestUniqueKeepOrder(t *testing.T) {
	got := uniqueKeepOrder([]string{"SIDCC", "__Secure-1PSIDTS", "SIDCC", "", "__Secure-1PSIDTS"})
	if strings.Join(got, ",") != "SIDCC,__Secure-1PSIDTS" {
		t.Fatalf("got %v", got)
	}
}

func TestMin1PSIDTSInterval(t *testing.T) {
	if min1PSIDTSInterval < 60*time.Second {
		t.Fatalf("地板太短会 429: %s", min1PSIDTSInterval)
	}
}

// #73 的原样响应体：等待秒数从 identity.hfcr 取；取不到或越界用默认轮转间隔。
func TestRotateRetryAfter(t *testing.T) {
	cases := []struct {
		body string
		want time.Duration
	}{
		{")]}'\n\n[[\"identity.hfcr\",600],[\"di\",12]]", 600 * time.Second},
		{")]}'\n\n[[\"identity.hfcr\",120]]", 120 * time.Second},
		{")]}'\n\n[[\"identity.hfcr\",5]]", defaultRotateInterval},
		{")]}'\n\n[[\"di\",12]]", defaultRotateInterval},
		{"", defaultRotateInterval},
	}
	for _, c := range cases {
		if got := rotateRetryAfter([]byte(c.body)); got != c.want {
			t.Errorf("rotateRetryAfter(%q) = %s, want %s", c.body, got, c.want)
		}
	}
}

func TestSIDCCBackoff(t *testing.T) {
	const id = 987654
	if sidccBackoffLeft(id) != 0 {
		t.Fatal("fresh account should not be in backoff")
	}
	noteSIDCCBackoff(id, time.Minute)
	if left := sidccBackoffLeft(id); left <= 50*time.Second || left > time.Minute {
		t.Fatalf("want ~1m backoff after 429, got %s", left)
	}
	noteSIDCCBackoff(id, -time.Second)
	if sidccBackoffLeft(id) != 0 {
		t.Fatal("backoff should end once the deadline passes")
	}
}

// 只有凭据被拒（401/403）才值得去打 /app 确认；网络错误、限流不触发（#106）。
func TestRotateErrIsAuth(t *testing.T) {
	cases := map[string]bool{
		"RotateCookies 1PSIDTS 返回 HTTP 401（Chrome 导出的 cookie 可能受设备绑定限制，建议用 Firefox 重新导出）: x": true,
		"RotateCookies 1PSIDTS 返回 HTTP 403: x":    true,
		"RotateCookies 1PSIDTS 返回 HTTP 429: x":    false,
		"SIDCC 保活被限流，5m0s 后再试":                    false,
		`Post "https://accounts.google.com": EOF`: false,
	}
	for msg, want := range cases {
		if got := rotateErrIsAuth(errors.New(msg)); got != want {
			t.Errorf("%q: got %v want %v", msg, got, want)
		}
	}
	if rotateErrIsAuth(nil) {
		t.Error("nil 不算")
	}
}

func TestSIDCCExponentialBackoffAndReset(t *testing.T) {
	const id int64 = 987655
	defer resetSIDCCBackoff(id)
	resetSIDCCBackoff(id)

	want := []time.Duration{
		10 * time.Minute,
		30 * time.Minute,
		1 * time.Hour,
		2 * time.Hour,
		6 * time.Hour,
		6 * time.Hour,
	}
	for i, w := range want {
		if got := noteSIDCCRateLimited(id, 10*time.Minute); got != w {
			t.Fatalf("streak %d: got %s, want %s", i+1, got, w)
		}
	}
	// Extension sync resets backoff and marks recent sync.
	noteExtensionSync(id)
	defer func() {
		extSyncMu.Lock()
		delete(extSyncLastAt, id)
		extSyncMu.Unlock()
	}()
	if left := sidccBackoffLeft(id); left != 0 {
		t.Fatalf("extension sync should reset SIDCC backoff, got %s", left)
	}
	if !extensionSyncedWithin(id, 20*time.Minute) {
		t.Fatal("expected account to be marked as recently synced by extension")
	}
	if got := noteSIDCCRateLimited(id, 10*time.Minute); got != 10*time.Minute {
		t.Fatalf("after reset first streak should be 10m, got %s", got)
	}
}

func TestConfiguredRotateInterval(t *testing.T) {
	rtMu.Lock()
	prev := rtVal.RotateIntervalMin
	rtVal.RotateIntervalMin = 25
	rtMu.Unlock()
	defer func() {
		rtMu.Lock()
		rtVal.RotateIntervalMin = prev
		rtMu.Unlock()
	}()
	if got := configuredRotateInterval(); got != 25*time.Minute {
		t.Fatalf("got %s, want 25m", got)
	}
}

func TestRotateAccountSerializesConcurrent1PSIDTSAndPreservesNewestCookie(t *testing.T) {
	const initial = "SAPISID=sap; __Secure-1PSID=psid; __Secure-1PSIDTS=oldts; SIDCC=olds"
	id, err := accountAdd("concurrent-rotate", initial, "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = accountDelete(id)
		resetAccountRotateCooldown(id)
	})

	var psidtsPosts, pageGets, sidccPosts atomic.Int32
	proxy := withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		hdr := make(http.Header)
		var body string
		switch {
		case r.Method == "POST" && strings.Contains(r.URL.Path, "/RotateCookies"):
			raw, _ := io.ReadAll(r.Body)
			if string(raw) == rotate1PSIDTSBody {
				n := psidtsPosts.Add(1)
				time.Sleep(15 * time.Millisecond)
				hdr.Add("Set-Cookie", fmt.Sprintf("__Secure-1PSIDTS=ts_%d; Domain=.google.com; Secure", n))
			} else {
				sidccPosts.Add(1)
				hdr.Add("Set-Cookie", "SIDCC=sidcc_fresh; Domain=.google.com; Secure")
			}
			body = ")]}'\n[]"
		case r.Method == "GET" && strings.Contains(r.URL.Path, "/RotateCookiesPage"):
			pageGets.Add(1)
			body = `init('123456', 658.0, 0.0, 0.0, 600.0)`
		default:
			return nil, fmt.Errorf("unexpected request %s %s", r.Method, r.URL.String())
		}
		return &http.Response{StatusCode: 200, Header: hdr, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	bindAccountProxy(id, 99901202)
	_ = proxy

	acct := *accountByID(id)
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _, _ = rotateAccount(acct)
		}()
	}
	wg.Wait()

	if got := psidtsPosts.Load(); got != 1 {
		t.Fatalf("concurrent rotateAccount fired %d 1PSIDTS POSTs, want 1", got)
	}
	if got := pageGets.Load(); got != 1 {
		t.Fatalf("concurrent rotateAccount fired %d RotateCookiesPage GETs, want 1", got)
	}
	if got := sidccPosts.Load(); got != 1 {
		t.Fatalf("concurrent rotateAccount fired %d SIDCC POSTs, want 1", got)
	}
	updated := accountByID(id)
	if updated == nil || !strings.Contains(updated.Cookie, "__Secure-1PSIDTS=ts_1") || !strings.Contains(updated.Cookie, "SIDCC=sidcc_fresh") {
		t.Fatalf("newest rotated cookies were lost or clobbered: %+v", updated)
	}
}

func TestRotateAccountSkipsRedundantSIDCCAndShortCircuits401(t *testing.T) {
	t.Run("skip SIDCC POST when 1PSIDTS already refreshed 1PSIDCC", func(t *testing.T) {
		const initial = "SAPISID=sap_s; __Secure-1PSID=psid_s; __Secure-1PSIDTS=oldts; __Secure-1PSIDCC=oldcc"
		id, err := accountAdd("skip-sidcc", initial, "")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = accountDelete(id) })

		var pageGets, rotatePosts atomic.Int32
		withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
			hdr := make(http.Header)
			switch {
			case r.Method == "POST" && strings.Contains(r.URL.Path, "/RotateCookies"):
				rotatePosts.Add(1)
				hdr.Add("Set-Cookie", "__Secure-1PSIDTS=newts; Domain=.google.com; Secure")
				hdr.Add("Set-Cookie", "__Secure-1PSIDCC=newcc; Domain=.google.com; Secure")
				return &http.Response{StatusCode: 200, Header: hdr, Body: io.NopCloser(strings.NewReader(")]}'\n[]")), Request: r}, nil
			case r.Method == "GET" && strings.Contains(r.URL.Path, "/RotateCookiesPage"):
				pageGets.Add(1)
				return &http.Response{StatusCode: 200, Header: hdr, Body: io.NopCloser(strings.NewReader(`init('123456', 658.0, 0.0, 0.0, 600.0)`)), Request: r}, nil
			default:
				return nil, fmt.Errorf("unexpected %s %s", r.Method, r.URL.String())
			}
		})
		bindAccountProxy(id, 99901202)

		_, names, err := rotateAccount(*accountByID(id))
		if err != nil {
			t.Fatalf("rotateAccount failed: %v", err)
		}
		// Concurrent/immediate second call within 60s must also skip rotateSIDCC (no double-tap 429).
		if _, _, err2 := rotateAccount(*accountByID(id)); err2 != nil {
			t.Fatalf("immediate follow-up rotateAccount failed: %v", err2)
		}
		if rotatePosts.Load() != 1 || pageGets.Load() != 0 {
			t.Fatalf("expected 1 POST and 0 RotateCookiesPage GETs (no double-tap 429), got posts=%d gets=%d", rotatePosts.Load(), pageGets.Load())
		}
		if !hasSIDCCCookieName(names) {
			t.Fatalf("expected 1PSIDCC in refreshed names, got %v", names)
		}
	})

	t.Run("429 on 1PSIDTS skips SIDCC instead of double-tapping rate-limited endpoint", func(t *testing.T) {
		const initial = "SAPISID=sap_429; __Secure-1PSID=psid_429; __Secure-1PSIDTS=ts429"
		id, err := accountAdd("rl-429", initial, "")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = accountDelete(id) })

		var pageGets, rotatePosts atomic.Int32
		withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
			switch {
			case r.Method == "POST" && strings.Contains(r.URL.Path, "/RotateCookies"):
				rotatePosts.Add(1)
				return &http.Response{StatusCode: 429, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(")]}'\n[[\"identity.hfcr\",600]]")), Request: r}, nil
			case r.Method == "GET" && strings.Contains(r.URL.Path, "/RotateCookiesPage"):
				pageGets.Add(1)
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`init('123456', 658.0, 0.0, 0.0, 600.0)`)), Request: r}, nil
			default:
				return nil, fmt.Errorf("unexpected %s %s", r.Method, r.URL.String())
			}
		})
		bindAccountProxy(id, 99901202)

		if _, _, err := rotateAccount(*accountByID(id)); err == nil {
			t.Fatal("expected 429 error from rotateAccount")
		}
		if _, _, err := rotateAccount(*accountByID(id)); err == nil {
			t.Fatal("expected cooldown rate-limit error on immediate retry")
		}
		if rotatePosts.Load() != 1 || pageGets.Load() != 0 {
			t.Fatalf("429 on 1PSIDTS must not fall through to rotateSIDCC, got posts=%d gets=%d", rotatePosts.Load(), pageGets.Load())
		}
	})

	t.Run("401 on 1PSIDTS skips SIDCC and cooldown error does not trigger rotateErrIsAuth", func(t *testing.T) {
		const initial = "SAPISID=sap_401; __Secure-1PSID=psid_401; __Secure-1PSIDTS=deadts"
		id, err := accountAdd("auth-401", initial, "")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = accountDelete(id) })

		var pageGets, rotatePosts atomic.Int32
		withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
			switch {
			case r.Method == "POST" && strings.Contains(r.URL.Path, "/RotateCookies"):
				rotatePosts.Add(1)
				return &http.Response{StatusCode: 401, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(")]}'\n[[\"identity.hfcr\",600]]")), Request: r}, nil
			case r.Method == "GET" && strings.Contains(r.URL.Path, "/RotateCookiesPage"):
				pageGets.Add(1)
				return &http.Response{StatusCode: 401, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("")), Request: r}, nil
			default:
				return nil, fmt.Errorf("unexpected %s %s", r.Method, r.URL.String())
			}
		})
		bindAccountProxy(id, 99901202)

		acct := *accountByID(id)
		_, _, err1 := rotateAccount(acct)
		if !rotateErrIsAuth(err1) {
			t.Fatalf("first rotate should return auth error, got %v", err1)
		}
		_, _, err2 := rotateAccount(acct)
		if !errors.Is(err2, errRotate1PSIDTSAuthCooldown) || rotateErrIsAuth(err2) {
			t.Fatalf("cooldown retry must return non-auth sentinel so rotateAllAccounts won't hammer /app, got %v", err2)
		}
		if rotatePosts.Load() != 1 || pageGets.Load() != 0 {
			t.Fatalf("401 must not hammer RotateCookiesPage or double-POST, got posts=%d gets=%d", rotatePosts.Load(), pageGets.Load())
		}
	})
}

func TestRotateStatePersistsAcrossRestartAndSkipsRecentAccounts(t *testing.T) {
	id := addTestAccount(t, "persist-rotate")
	oldRT := rtCfg()
	t.Cleanup(func() {
		rtMu.Lock()
		rtVal = oldRT
		rtMu.Unlock()
		rotLastMu.Lock()
		delete(rotLastAt, id)
		rotLastMu.Unlock()
		psidtsMu.Lock()
		delete(psidtsLastAt, id)
		psidtsMu.Unlock()
		resetSIDCCBackoff(id)
		extSyncMu.Lock()
		delete(extSyncLastAt, id)
		extSyncMu.Unlock()
		saveRotateState()
	})

	rtMu.Lock()
	rtVal.RotateIntervalMin = 20
	rtMu.Unlock()

	noteAccountRotated(id)
	noteSIDCCRateLimited(id, 0)
	noteExtensionSync(id)
	noteSIDCCRateLimited(id, 0)

	// Simulate restart: wipe in-memory rotate maps and reload from DB.
	rotLastMu.Lock()
	rotLastAt = map[int64]time.Time{}
	rotLastMu.Unlock()
	psidtsMu.Lock()
	psidtsLastAt = map[int64]time.Time{}
	psidtsMu.Unlock()
	sidccMu.Lock()
	sidccResumeAt = map[int64]time.Time{}
	sidccFailStreak = map[int64]int{}
	sidccMu.Unlock()
	extSyncMu.Lock()
	extSyncLastAt = map[int64]time.Time{}
	extSyncMu.Unlock()

	loadRotateState()

	if left := accountRotateRemaining(id, 20*time.Minute); left <= 18*time.Minute {
		t.Fatalf("expected ~20m remaining after reload, got %s", left)
	}
	if left := sidccBackoffLeft(id); left <= 8*time.Minute {
		t.Fatalf("expected SIDCC 429 backoff preserved across restart, got %s", left)
	}
	if !extensionSyncedWithin(id, 15*time.Minute) {
		t.Fatal("expected extension sync timestamp preserved across restart")
	}

	// rotateAllAccounts must skip this recently rotated account without any upstream calls.
	var hits atomic.Int32
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		hits.Add(1)
		return nil, fmt.Errorf("unexpected upstream rotate call: %s", r.URL.String())
	})
	bindAccountProxy(id, 99901202)
	next := rotateAllAccounts()
	if hits.Load() != 0 {
		t.Fatalf("recently rotated account should be skipped on restart, got %d upstream calls", hits.Load())
	}
	if next <= 0 || next > 20*time.Minute {
		t.Fatalf("unexpected next rotate delay: %s", next)
	}
}
