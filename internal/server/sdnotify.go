package server

import (
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Notifier sends sd_notify messages to systemd (§12.2: Type=notify,
// WatchdogSec=30s). A nil or zero Notifier sends nothing, as when the daemon
// runs outside systemd.
type Notifier struct {
	mu   sync.Mutex
	conn *net.UnixConn
}

// NotifierFromEnv connects to $NOTIFY_SOCKET and returns the watchdog ping
// interval: half of $WATCHDOG_USEC, or 0 when systemd expects no pings or
// expects them from another process ($WATCHDOG_PID). It clears the three
// variables so that llama-server and sandboxed commands never see them.
func NotifierFromEnv() (*Notifier, time.Duration, error) {
	sock := os.Getenv("NOTIFY_SOCKET")
	usec := os.Getenv("WATCHDOG_USEC")
	pid := os.Getenv("WATCHDOG_PID")
	os.Unsetenv("NOTIFY_SOCKET")
	os.Unsetenv("WATCHDOG_USEC")
	os.Unsetenv("WATCHDOG_PID")

	var every time.Duration
	if usec != "" && (pid == "" || pid == strconv.Itoa(os.Getpid())) {
		n, err := strconv.ParseInt(usec, 10, 64)
		if err != nil || n <= 0 {
			return nil, 0, fmt.Errorf("WATCHDOG_USEC=%q", usec)
		}
		every = time.Duration(n) * time.Microsecond / 2
	}
	if sock == "" {
		return &Notifier{}, every, nil
	}
	n, err := DialNotify(sock)
	return n, every, err
}

// DialNotify connects to a notify socket: a path, or an abstract name
// starting with "@".
func DialNotify(sock string) (*Notifier, error) {
	if !strings.HasPrefix(sock, "/") && !strings.HasPrefix(sock, "@") {
		return nil, fmt.Errorf("NOTIFY_SOCKET=%q: want a path or an @abstract name", sock)
	}
	conn, err := net.DialUnix("unixgram", nil, &net.UnixAddr{Name: sock, Net: "unixgram"})
	if err != nil {
		return nil, fmt.Errorf("notify socket: %w", err)
	}
	return &Notifier{conn: conn}, nil
}

// Send sends one datagram of newline-separated assignments.
func (n *Notifier) Send(lines ...string) error {
	if n == nil {
		return nil
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.conn == nil {
		return nil
	}
	_, err := n.conn.Write([]byte(strings.Join(lines, "\n") + "\n"))
	return err
}

// Ready says initialization is complete; systemd's watchdog starts counting.
func (n *Notifier) Ready(status string) error { return n.Send("READY=1", "STATUS="+status) }

// Status sets the text `systemctl status` shows.
func (n *Notifier) Status(status string) error { return n.Send("STATUS=" + status) }

// Extend asks systemd for d more before TimeoutStartSec or TimeoutStopSec
// stops the unit.
func (n *Notifier) Extend(d time.Duration, status string) error {
	return n.Send(fmt.Sprintf("EXTEND_TIMEOUT_USEC=%d", d.Microseconds()), "STATUS="+status)
}

// Watchdog is one keep-alive ping.
func (n *Notifier) Watchdog() error { return n.Send("WATCHDOG=1") }

// Stopping says shutdown has begun.
func (n *Notifier) Stopping(status string) error { return n.Send("STOPPING=1", "STATUS="+status) }

// Close closes the socket.
func (n *Notifier) Close() error {
	if n == nil || n.conn == nil {
		return nil
	}
	return n.conn.Close()
}
