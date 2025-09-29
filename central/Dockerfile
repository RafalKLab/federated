FROM node:20-alpine
WORKDIR /app

COPY package.json ./

RUN npm install --omit=dev
RUN npm install @aws-sdk/client-s3

COPY server.js ./

EXPOSE 8000
CMD ["npm","start"]
