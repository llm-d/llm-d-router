/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package sockopttest

import (
	"net"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"golang.org/x/sys/unix"
)

// UserTimeout returns the TCP_USER_TIMEOUT of conn, which must wrap a socket.
func UserTimeout(t testing.TB, conn net.Conn) time.Duration {
	t.Helper()

	sc, ok := conn.(syscall.Conn)
	require.True(t, ok, "%T does not expose its socket", conn)
	raw, err := sc.SyscallConn()
	require.NoError(t, err)

	var ms int
	var sockErr error
	require.NoError(t, raw.Control(func(fd uintptr) {
		ms, sockErr = unix.GetsockoptInt(int(fd), unix.IPPROTO_TCP, unix.TCP_USER_TIMEOUT)
	}))
	require.NoError(t, sockErr)
	return time.Duration(ms) * time.Millisecond
}
