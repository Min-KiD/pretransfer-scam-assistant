#!/bin/sh
# The host key lives in a volume (the GPU box's known_hosts stays valid across restarts); TUNNEL_PUBKEY (one public
# key line) may open the two forwards and nothing else.
set -eu
key=/etc/ssh/hostkey/ssh_host_ed25519_key
[ -f "$key" ] || ssh-keygen -q -t ed25519 -N "" -f "$key"
[ -n "${TUNNEL_PUBKEY:-}" ] || { echo "TUNNEL_PUBKEY is empty" >&2; exit 1; }
printf 'restrict,port-forwarding,permitlisten="0.0.0.0:8000",permitlisten="0.0.0.0:8100" %s\n' "$TUNNEL_PUBKEY" \
  > /etc/ssh/keys/tunnel
chmod 644 /etc/ssh/keys/tunnel
echo "tunnel host key (TUNNEL_HOSTKEY on the GPU box): $(cat "$key.pub" | cut -d' ' -f1-2)"
exec /usr/sbin/sshd -D -e
