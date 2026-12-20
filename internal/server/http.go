package server

import (
	"fmt"
	"net/http"
)

// NewHandler returns everything lightraild serves on port 8420, behind the
// browser guard: GET /v1/health and, on loopback only, the model
// administration routes (§11.5) when admin is not nil.
func NewHandler(g *Guard, h *Health, admin *Admin) http.Handler {
	mux := http.NewServeMux()
	if admin != nil {
		admin.Register(mux)
	}
	mux.Handle("GET /v1/health", h) // GET patterns also match HEAD
	mux.HandleFunc("/v1/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Allow", "GET, HEAD")
		writeRefusal(w, http.StatusMethodNotAllowed, fmt.Sprintf("%s is not allowed on /v1/health", r.Method))
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeRefusal(w, http.StatusNotFound, fmt.Sprintf("no route %s %s", r.Method, r.URL.Path))
	})
	return g.Wrap(mux)
}
