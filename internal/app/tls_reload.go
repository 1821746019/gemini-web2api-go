package app

import (
	"crypto/tls"
	"fmt"
	"os"
	"sync"
	"time"
)

const defaultTLSReloadCheckInterval = 30 * time.Second

// tlsCertReloader caches a parsed TLS certificate pair and hot-reloads it when
// either file's mtime changes (e.g. after acme.sh renews short-lived IP certs).
type tlsCertReloader struct {
	certPath      string
	keyPath       string
	checkInterval time.Duration

	mu        sync.RWMutex
	cert      *tls.Certificate
	certMod   time.Time
	keyMod    time.Time
	lastCheck time.Time
}

func newTLSCertReloader(certPath, keyPath string) (*tlsCertReloader, error) {
	r := &tlsCertReloader{
		certPath:      certPath,
		keyPath:       keyPath,
		checkInterval: defaultTLSReloadCheckInterval,
	}
	cert, certMod, keyMod, err := loadTLSPair(certPath, keyPath)
	if err != nil {
		return nil, err
	}
	r.cert = cert
	r.certMod = certMod
	r.keyMod = keyMod
	r.lastCheck = time.Now()
	return r, nil
}

func loadTLSPair(certPath, keyPath string) (*tls.Certificate, time.Time, time.Time, error) {
	certInfo, err := os.Stat(certPath)
	if err != nil {
		return nil, time.Time{}, time.Time{}, fmt.Errorf("stat tls cert %q: %w", certPath, err)
	}
	keyInfo, err := os.Stat(keyPath)
	if err != nil {
		return nil, time.Time{}, time.Time{}, fmt.Errorf("stat tls key %q: %w", keyPath, err)
	}
	pair, err := tls.LoadX509KeyPair(certPath, keyPath)
	if err != nil {
		return nil, time.Time{}, time.Time{}, fmt.Errorf("load tls keypair: %w", err)
	}
	return &pair, certInfo.ModTime(), keyInfo.ModTime(), nil
}

func (r *tlsCertReloader) GetCertificate(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	r.mu.RLock()
	if time.Since(r.lastCheck) < r.checkInterval {
		c := r.cert
		r.mu.RUnlock()
		return c, nil
	}
	r.mu.RUnlock()

	r.mu.Lock()
	defer r.mu.Unlock()
	if time.Since(r.lastCheck) < r.checkInterval {
		return r.cert, nil
	}
	r.lastCheck = time.Now()

	certInfo, err := os.Stat(r.certPath)
	if err != nil {
		logf("[tls] stat cert failed (keeping cached cert): %v", err)
		return r.cert, nil
	}
	keyInfo, err := os.Stat(r.keyPath)
	if err != nil {
		logf("[tls] stat key failed (keeping cached cert): %v", err)
		return r.cert, nil
	}
	if certInfo.ModTime().Equal(r.certMod) && keyInfo.ModTime().Equal(r.keyMod) {
		return r.cert, nil
	}

	pair, err := tls.LoadX509KeyPair(r.certPath, r.keyPath)
	if err != nil {
		// Keep serving the previous valid certificate if renewal is mid-write.
		logf("[tls] reload keypair failed (keeping cached cert): %v", err)
		return r.cert, nil
	}
	r.cert = &pair
	r.certMod = certInfo.ModTime()
	r.keyMod = keyInfo.ModTime()
	logf("[tls] reloaded certificate from %s", r.certPath)
	return r.cert, nil
}

func (r *tlsCertReloader) TLSConfig() *tls.Config {
	return &tls.Config{
		MinVersion:     tls.VersionTLS12,
		GetCertificate: r.GetCertificate,
	}
}
