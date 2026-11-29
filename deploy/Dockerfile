# syntax=docker/dockerfile:1.7
# Warpra server image:
#   docker build -f deploy/Dockerfile -t liceron/warpra-server .
# Build args: PACKAGE and BIN (default warpra-server), FEATURES (extra cargo features, optional).
ARG RUST_VERSION=1.93

FROM rust:${RUST_VERSION}-bookworm AS build
ARG PACKAGE=warpra-server
ARG BIN=warpra-server
ARG FEATURES=""
ARG CARGO_BUILD_JOBS=2
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS} CARGO_INCREMENTAL=0 CARGO_TERM_COLOR=never
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target,id=warpra-target-${PACKAGE} \
    cargo build --locked --release -p "${PACKAGE}" --bin "${BIN}" ${FEATURES:+--features "${FEATURES}"} \
    && install -D -m 0755 "target/release/${BIN}" "/out/${BIN}"

FROM debian:bookworm-slim AS runtime
ARG BIN=warpra-server
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 warpra && useradd --system --uid 10001 --gid warpra --home /app warpra \
    && mkdir -p /app/data /app/config && chown -R warpra:warpra /app
COPY --from=build /out/ /usr/local/bin/
ENV SERVICE_BIN=${BIN} RUST_LOG=info
USER warpra
WORKDIR /app
# tini forwards SIGTERM so the server drains in-flight runs and exits cleanly on `docker stop`.
ENTRYPOINT ["/usr/bin/tini", "--", "/bin/sh", "-c", "exec /usr/local/bin/${SERVICE_BIN} \"$@\"", "--"]
