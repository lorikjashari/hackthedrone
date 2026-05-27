const { createProxyMiddleware } = require('http-proxy-middleware');

module.exports = function (app) {
  const backendProxy = createProxyMiddleware({
    target: 'http://localhost:3000',
    changeOrigin: true,
    ws: true,
    secure: false,
  });

  app.use('/generate-qr', backendProxy);
  app.use('/logs', backendProxy);
  app.use('/get-ip', backendProxy);
  app.use('/signaling', backendProxy);
  // Do NOT proxy '/ws' - keep CRA HMR socket on the dev server.
  // Stale clients connecting to '/ws' should be updated to use '/signaling'.
};