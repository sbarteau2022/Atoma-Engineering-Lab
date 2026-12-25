// One streamed request with Go's net/http (packet XPORT-3, called by
// ../interop.sh). Provenance: written in this repository (2026-12-25).
package main

import (
	"bufio"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
)

func main() {
	root, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatal(err)
	}
	roots := x509.NewCertPool()
	roots.AppendCertsFromPEM(root)
	client := http.Client{Transport: &http.Transport{
		ForceAttemptHTTP2: os.Args[3] == "2",
		TLSClientConfig:   &tls.Config{RootCAs: roots},
	}}
	resp, err := client.Post(os.Args[2], "application/json", strings.NewReader(os.Args[4]))
	if err != nil {
		log.Fatal(err)
	}
	events, last := 0, ""
	lines := bufio.NewScanner(resp.Body)
	for lines.Scan() {
		if name, ok := strings.CutPrefix(lines.Text(), "event: "); ok {
			events, last = events+1, name
		}
	}
	if err := lines.Err(); err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.StatusCode, resp.Proto, tls.VersionName(resp.TLS.Version), resp.TLS.CurveID, events, "events, last:", last)
}
