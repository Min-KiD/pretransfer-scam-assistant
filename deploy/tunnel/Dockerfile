# The app box's end of the GPU box's reverse tunnel (EXPERIMENTS.md, D2): sshd for one user, `tunnel`, whose key may
# only open the two remote forwards 0.0.0.0:8000 (chat model) and 0.0.0.0:8100 (OCR) inside this container. No shell,
# no pty, no other forwarding. The forwarded ports are reachable from the compose network only (docker-compose.yml
# publishes 2222).
FROM alpine:3.22
RUN apk add --no-cache openssh-server \
 && adduser -D -H -s /sbin/nologin tunnel \
 && sed -i 's/^tunnel:!/tunnel:*/' /etc/shadow \
 && mkdir -p /etc/ssh/hostkey /etc/ssh/keys
COPY sshd_config /etc/ssh/sshd_config
COPY entrypoint.sh /entrypoint.sh
EXPOSE 2222
ENTRYPOINT ["/bin/sh", "/entrypoint.sh"]
