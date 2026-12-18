FROM node:22 AS build

# Choose the working directory for the app
WORKDIR /app

# COPY 
COPY package.json ./
COPY package-lock.json ./

RUN npm ci

COPY . .

RUN npm run build

# run the actual web
FROM node:22-slim AS run

WORKDIR /app

COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static

ENV HOSTNAME=0.0.0.0
ENV PORT=3000

USER node

CMD ["node", "server.js"]

