# syntax=docker/dockerfile:1.7
# Frontend image: Vue SPA built to static files, served by nginx, which also
# reverse-proxies the API paths to the backend (API_UPSTREAM).

# ---- build ------------------------------------------------------------------
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY . .
RUN npm run build

# ---- runtime ----------------------------------------------------------------
FROM nginx:1.27-alpine AS runtime
# The official image renders /etc/nginx/templates/*.template with envsubst at
# startup, so the API address is set per environment without a rebuild.
ENV API_UPSTREAM=http://api:8000
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
