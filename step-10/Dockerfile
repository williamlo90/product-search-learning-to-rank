FROM python:3.13.6-slim-bookworm@sha256:2b09112b54420d2e3e814f2cbe34e8e54d32b8c5abd4e72e89cda4758fc6400a AS sqlite-builder
WORKDIR /build
COPY builder.lock /build/builder.lock
COPY sqlite3.c /build/sqlite3.c
RUN --mount=type=bind,source=wheels,target=/wheels \
    python -m pip install --no-index --no-deps --require-hashes --find-links=/wheels -r builder.lock
RUN mkdir /sqlite && python -m ziglang cc -target x86_64-linux-gnu -O2 -shared -fPIC \
    -DSQLITE_THREADSAFE=1 -DSQLITE_ENABLE_FTS5 -DSQLITE_ENABLE_COLUMN_METADATA \
    -DSQLITE_ENABLE_MATH_FUNCTIONS sqlite3.c -Wl,-soname,libsqlite3.so.0 \
    -o /sqlite/libsqlite3.so.0 -lm -lpthread -ldl

FROM python:3.13.6-slim-bookworm@sha256:2b09112b54420d2e3e814f2cbe34e8e54d32b8c5abd4e72e89cda4758fc6400a
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HOME=/tmp LD_LIBRARY_PATH=/opt/sqlite
WORKDIR /app
COPY requirements.lock /opt/requirements.lock
RUN --mount=type=bind,source=wheels,target=/wheels \
    python -m pip install --no-cache-dir --no-index --no-deps --require-hashes --find-links=/wheels -r /opt/requirements.lock \
    && python -m pip check
COPY --from=sqlite-builder /sqlite/libsqlite3.so.0 /opt/sqlite/libsqlite3.so.0
COPY app /app
COPY entrypoint.py /opt/entrypoint.py
COPY payload.json /opt/payload.json
ARG CONTEXT_ID
LABEL project1.context_id=$CONTEXT_ID project1.stage="step-10-local"
ENV USER=project1 TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health',timeout=4)"]
ENTRYPOINT ["python", "/opt/entrypoint.py"]
