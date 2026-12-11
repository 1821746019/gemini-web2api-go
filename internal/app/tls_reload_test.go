package app

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"encoding/pem"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func writeSelfSignedCertPair(t *testing.T, certPath, keyPath string, serial int64) {
	t.Helper()
	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(serial),
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		t.Fatalf("create cert: %v", err)
	}
	keyDER, err := x509.MarshalECPrivateKey(priv)
	if err != nil {
		t.Fatalf("marshal key: %v", err)
	}
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})
	if err := os.WriteFile(certPath, certPEM, 0o600); err != nil {
		t.Fatalf("write cert: %v", err)
	}
	if err := os.WriteFile(keyPath, keyPEM, 0o600); err != nil {
		t.Fatalf("write key: %v", err)
	}
}

func TestTLSCertReloader_InitAndHotReload(t *testing.T) {
	dir := t.TempDir()
	certPath := filepath.Join(dir, "fullchain.pem")
	keyPath := filepath.Join(dir, "privkey.pem")

	if _, err := newTLSCertReloader(certPath, keyPath); err == nil {
		t.Fatal("expected error for missing cert files")
	}

	writeSelfSignedCertPair(t, certPath, keyPath, 1001)
	reloader, err := newTLSCertReloader(certPath, keyPath)
	if err != nil {
		t.Fatalf("newTLSCertReloader failed: %v", err)
	}
	reloader.checkInterval = 0

	got1, err := reloader.GetCertificate(nil)
	if err != nil {
		t.Fatalf("GetCertificate 1: %v", err)
	}
	leaf1, err := x509.ParseCertificate(got1.Certificate[0])
	if err != nil || leaf1.SerialNumber.Int64() != 1001 {
		t.Fatalf("expected serial 1001, got %v (err=%v)", leaf1.SerialNumber, err)
	}

	// Replace with rotated cert and advance mtime explicitly.
	writeSelfSignedCertPair(t, certPath, keyPath, 2002)
	future := time.Now().Add(2 * time.Second)
	_ = os.Chtimes(certPath, future, future)
	_ = os.Chtimes(keyPath, future, future)

	got2, err := reloader.GetCertificate(nil)
	if err != nil {
		t.Fatalf("GetCertificate 2: %v", err)
	}
	leaf2, err := x509.ParseCertificate(got2.Certificate[0])
	if err != nil || leaf2.SerialNumber.Int64() != 2002 {
		t.Fatalf("expected hot-reloaded serial 2002, got %v (err=%v)", leaf2.SerialNumber, err)
	}

	// Corrupt cert file: must keep serving cached valid cert without error.
	if err := os.WriteFile(certPath, []byte("not-a-cert"), 0o600); err != nil {
		t.Fatalf("corrupt cert: %v", err)
	}
	future2 := future.Add(2 * time.Second)
	_ = os.Chtimes(certPath, future2, future2)

	got3, err := reloader.GetCertificate(nil)
	if err != nil {
		t.Fatalf("GetCertificate on corrupt file should keep cached cert, got err: %v", err)
	}
	leaf3, err := x509.ParseCertificate(got3.Certificate[0])
	if err != nil || leaf3.SerialNumber.Int64() != 2002 {
		t.Fatalf("expected cached serial 2002, got %v (err=%v)", leaf3.SerialNumber, err)
	}

	// Concurrent handshake reads must be race-free.
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if c, err := reloader.GetCertificate(nil); err != nil || c == nil {
				t.Errorf("concurrent GetCertificate failed: cert=%v err=%v", c, err)
			}
		}()
	}
	wg.Wait()
}
