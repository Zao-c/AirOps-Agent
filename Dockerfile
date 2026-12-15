FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 airops && useradd --uid 10001 --gid 10001 --no-create-home airops
COPY requirements.txt constraints.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY backend/ backend/
COPY frontend/ frontend/
COPY data/policies/ data/policies/
COPY data/events/ data/events/
RUN mkdir -p artifacts data/processed && chown -R airops:airops artifacts data/processed
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health/live', timeout=3).close()"
ENTRYPOINT ["python", "-m", "backend.main"]
CMD ["--demo"]
