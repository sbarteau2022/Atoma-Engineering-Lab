// The peer of crates/om-server/examples/stream_clock.rs: the same stream of
// the same bytes at the same pace, sent by Go's net/http, for the same client
// to measure (packet XPORT-3, ONE_MIND.md section 8.4.56). With -every-us 0 it
// still writes an event for each token, where the other gathers what is ready.
// Needs go 1.24 or later (http.Protocols).
//
// Provenance: written in this repository (2026-12-25, packet XPORT-3).
//
//	go run main.go -listen ADDR -every-us N [-tls-cert F -tls-key F]
package main

import (
	"crypto/tls"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"time"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:0", "")
	every := flag.Int("every-us", 10000, "")
	cert := flag.String("tls-cert", "", "")
	key := flag.String("tls-key", "", "")
	flag.Parse()
	http.HandleFunc("POST /v1/generate", func(w http.ResponseWriter, r *http.Request) {
		var ask struct {
			Max int `json:"max_new_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&ask); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		out := http.NewResponseController(w)
		w.Header().Set("content-type", "text/event-stream")
		w.WriteHeader(200)
		out.Flush()
		var clock <-chan time.Time
		if *every > 0 {
			t := time.NewTicker(time.Duration(*every) * time.Microsecond)
			defer t.Stop()
			clock = t.C
		}
		for range ask.Max {
			if clock != nil {
				<-clock
			}
			fmt.Fprintf(w, "event: token\ndata: {\"t\":[%d]}\n\n", uint32(time.Now().UnixMicro()))
			if out.Flush() != nil {
				return
			}
		}
		fmt.Fprint(w, "event: done\ndata: {}\n\n")
	})
	var speaks http.Protocols
	speaks.SetHTTP1(true)
	speaks.SetHTTP2(true)
	speaks.SetUnencryptedHTTP2(true)
	srv := &http.Server{Protocols: &speaks, TLSConfig: &tls.Config{MinVersion: tls.VersionTLS13}}
	l, err := net.Listen("tcp", *listen)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("listening", l.Addr())
	if *cert != "" {
		log.Fatal(srv.ServeTLS(l, *cert, *key))
	}
	log.Fatal(srv.Serve(l))
}
