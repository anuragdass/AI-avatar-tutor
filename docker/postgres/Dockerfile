# PostgreSQL with vector search (pgvector) and BM25 keyword search (pg_textsearch).
FROM scratch AS package-amd64
ADD --checksum=sha256:3cb5e370ec4f3f2903c804600ffd4db307f86d440824ba293713f70300232bc9 \
    https://github.com/timescale/pg_textsearch/releases/download/v1.7.0/pg-textsearch-v1.7.0-pg18-amd64.zip /package.zip

FROM scratch AS package-arm64
ADD --checksum=sha256:f97d95b04e5b749f7cac15ab73228542a206ce29d66973fe3562aeb6dca6ade8 \
    https://github.com/timescale/pg_textsearch/releases/download/v1.7.0/pg-textsearch-v1.7.0-pg18-arm64.zip /package.zip

FROM package-${TARGETARCH} AS package

FROM busybox:1.37 AS unpacked
COPY --from=package /package.zip /tmp/
RUN mkdir /package && unzip /tmp/package.zip -d /package

FROM pgvector/pgvector:1.0.0-pg18-trixie
COPY --from=unpacked /package /tmp/package
RUN dpkg -i /tmp/package/*.deb \
    && rm -r /tmp/package \
    && echo "shared_preload_libraries = 'pg_textsearch'" >> /usr/share/postgresql/postgresql.conf.sample
