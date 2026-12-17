//go:build !sqlite_fts5

package store

// Without the tag the program would build and then fail on its first bank
// search, so the build fails here instead.
var _ = use_make_or_add_the_flag_tags_sqlite_fts5
