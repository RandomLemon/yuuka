//go:build hip && linux

package hip

// Central cgo link directives for libyuuka_hip. The default path supports the
// source-tree `cmake -B build` layout with no environment setup. Overrides:
// pass CGO_LDFLAGS="-L<dir> -lyuuka_hip -Wl,-rpath,<dir>" (cgo evaluates it before
// these defaults, so custom -L and rpath win link and runtime resolution), or
// use scripts/hip_env.sh, scripts/build_and_test_hip.sh, or PKG_CONFIG_PATH.

/*
#cgo LDFLAGS: -L${SRCDIR}/../../build -lyuuka_hip -Wl,-rpath,${SRCDIR}/../../build
*/
import "C"
