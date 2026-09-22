#!/usr/bin/env bash
# F-4: measure a real edge<->server link and emit a calibration/link_profiles.yaml entry.
#
#   ./scripts/remote/link_bench.sh <ssh-host> <profile-name> [size-MB]
#   ./scripts/remote/link_bench.sh avandevoorde3@login-ice.pace.gatech.edu campus_wan_ice 256
#
# WHY NOT iperf3: university clusters firewall inbound connections, so an iperf3
# server on PACE is unreachable from a laptop and one on a NAT'd laptop is
# unreachable from PACE. SSH is the channel that works in both directions, so we
# measure through it and declare the caveat rather than reporting a number we could
# not actually obtain.
#
# CAVEAT, recorded in the output: SSH throughput is bounded by cipher CPU as well as
# by the network. A fast AEAD cipher is selected below, and the result is a LOWER
# BOUND on link bandwidth. For KV transfer that is arguably the more honest number --
# a real deployment would encrypt too -- but it is not line rate.
#
# PORTABILITY NOTES (both found the hard way on this project's own laptop):
#   * /usr/bin/time is NOT installed on Arch by default. We time with bash + date.
#   * ICMP to PACE is blocked, so `ping` reports 100% loss. RTT is measured with a
#     TCP handshake to the SSH port instead, which is ~1 RTT and needs no extra tools.
#   * PACE refuses key auth: it wants password + Duo 2FA, which BatchMode cannot do.
#     Authenticate ONCE interactively into a ControlMaster socket, then point this
#     script at it. Set SSH_CONTROL to the socket path:
#
#       ssh -f -N -M -S ~/.ssh/cm-pace-ice -o ControlPersist=2h \
#           avandevoorde3@login-ice.pace.gatech.edu          # password + Duo here
#       SSH_CONTROL=~/.ssh/cm-pace-ice ./scripts/remote/link_bench.sh \
#           avandevoorde3@login-ice.pace.gatech.edu campus_wan_ice 256
#
#     Multiplexed sessions add no new handshake, so this does not distort throughput;
#     it does mean every stream shares one TCP connection, which is recorded below.
set -euo pipefail

HOST="${1:?usage: link_bench.sh <ssh-host> <profile-name> [size-MB]}"
NAME="${2:?profile name, e.g. campus_wan_ice}"
MB="${3:-256}"
CIPHER="aes128-gcm@openssh.com"   # AES-NI accelerated
HOSTNAME_ONLY="${HOST#*@}"
PORT=22
SSH_CONTROL="${SSH_CONTROL:-}"

# With a ControlMaster socket the cipher is fixed by the master, so -c would be
# ignored; without one we select it ourselves.
if [ -n "$SSH_CONTROL" ]; then
    SSH_OPTS=( -S "$SSH_CONTROL" -o BatchMode=yes )
    MUX="yes (shared master connection)"
else
    SSH_OPTS=( -c "$CIPHER" -o BatchMode=yes )
    MUX="no"
fi

die() { echo "ERROR: $*" >&2; exit 1; }
now_ns() { date +%s%N; }

# --- preflight: fail fast and usefully -------------------------------------
echo "==> preflight"
if ! timeout 5 bash -c "exec 3<>/dev/tcp/$HOSTNAME_ONLY/$PORT" 2>/dev/null; then
    cat >&2 <<MSG
ERROR: cannot reach $HOSTNAME_ONLY:$PORT

  Georgia Tech PACE (both Phoenix and ICE) is not reachable from off campus
  without the GT VPN. Connect GlobalProtect (vpn.gatech.edu) and retry.

  Check with:
    ip -br addr | grep -E 'tun|gpd'                       # a VPN interface should appear
    timeout 5 bash -c 'exec 3<>/dev/tcp/$HOSTNAME_ONLY/22' && echo reachable

  NOTE FOR THE WRITE-UP: if you measure over the VPN, the number includes tunnel
  overhead. Record that in the profile -- it is arguably more representative of a
  real lab-to-cluster link, but it must not be labelled as a bare network path.
MSG
    exit 1
fi
if [ -n "$SSH_CONTROL" ] && [ ! -S "$SSH_CONTROL" ]; then
    die "SSH_CONTROL=$SSH_CONTROL is not a socket. Open the master first:
    ssh -f -N -M -S $SSH_CONTROL -o ControlPersist=2h $HOST"
fi
ssh "${SSH_OPTS[@]}" -o ConnectTimeout=10 "$HOST" true 2>/dev/null || die "SSH to $HOST failed.
  PACE wants password + Duo, which BatchMode cannot answer. Open a ControlMaster
  socket interactively, then re-run with SSH_CONTROL set:
    ssh -f -N -M -S ~/.ssh/cm-pace -o ControlPersist=2h $HOST
    SSH_CONTROL=~/.ssh/cm-pace $0 $HOST $NAME $MB"
echo "    reachable, auth OK (multiplexed: $MUX)"

# --- RTT: TCP handshake, since ICMP is commonly blocked ---------------------
echo "==> RTT (TCP handshake to :$PORT, 9 samples)"
samples=()
for _ in $(seq 9); do
    t0=$(now_ns)
    timeout 5 bash -c "exec 3<>/dev/tcp/$HOSTNAME_ONLY/$PORT" 2>/dev/null || continue
    t1=$(now_ns)
    samples+=( $(( (t1 - t0) / 1000 )) )   # microseconds
done
[ "${#samples[@]}" -gt 0 ] || die "no successful TCP connects"
RTT_MS=$(printf '%s\n' "${samples[@]}" | sort -n | awk '{a[NR]=$1} END{printf "%.3f", a[int(NR/2)+1]/1000}')
RTT_SRC="median of ${#samples[@]} TCP handshakes to :$PORT (ICMP is blocked on PACE)"
echo "    RTT ~= ${RTT_MS} ms"

# --- throughput ------------------------------------------------------------
echo "==> downstream (server -> edge), ${MB} MB"
t0=$(now_ns)
ssh "${SSH_OPTS[@]}" "$HOST" "dd if=/dev/zero bs=1M count=$MB 2>/dev/null" > /dev/null
t1=$(now_ns)
DOWN_BPS=$(awk -v mb="$MB" -v ns="$((t1-t0))" 'BEGIN{printf "%.6g", mb*1048576*8/(ns/1e9)}')
echo "    $(awk -v b="$DOWN_BPS" 'BEGIN{printf "%.1f", b/1e6}') Mb/s"

echo "==> upstream (edge -> server), ${MB} MB"
t0=$(now_ns)
dd if=/dev/zero bs=1M count="$MB" 2>/dev/null | ssh "${SSH_OPTS[@]}" "$HOST" "cat > /dev/null"
t1=$(now_ns)
UP_BPS=$(awk -v mb="$MB" -v ns="$((t1-t0))" 'BEGIN{printf "%.6g", mb*1048576*8/(ns/1e9)}')
echo "    $(awk -v b="$UP_BPS" 'BEGIN{printf "%.1f", b/1e6}') Mb/s"

VPN="no"
ip -br addr 2>/dev/null | grep -qE '^(tun|gpd|ppp)' && VPN="yes"

cat <<YAML

# ---- paste into calibration/link_profiles.yaml, under profiles: ----
  - name: $NAME
    measured: true
    measured_on: "$(date +%Y-%m-%d)"
    measured_by: ""
    endpoint_a: "$(uname -n)"
    endpoint_b: "$HOST"
    over_vpn: $VPN          # true => the number INCLUDES tunnel overhead; say so when citing
    method: "ssh dd, ${MB} MB -- LOWER BOUND, cipher-limited"
    multiplexed: "$MUX"     # shared ControlMaster connection; no per-stream handshake
    rtt_source: "$RTT_SRC"
    bandwidth_bps: $DOWN_BPS        # server -> edge: the direction that matters for KV fetch
    bandwidth_up_bps: $UP_BPS       # edge -> server: KV offload
    rtt_s: $(awk -v m="$RTT_MS" 'BEGIN{printf "%.6g", m/1000}')
    availability: 1.0
YAML
