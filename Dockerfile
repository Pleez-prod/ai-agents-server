FROM europe-docker.pkg.dev/ai-prod-pleez/docker-registry/ai-base-slim-image-server:latest
LABEL maintainer="AI Pleez"

WORKDIR /app

EXPOSE 8080

COPY dist/agents_server-*.whl /app/

RUN pip install agents_server-*.whl --no-cache-dir

CMD ["python", "-m", "agents_server.app"]
