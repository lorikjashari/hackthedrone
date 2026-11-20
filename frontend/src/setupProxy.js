const { createProxyMiddleware } = require('http-proxy-middleware');

module.exports = function (app) {
  const backendProxy = createProxyMiddleware({
    target: 'http://localhost:3000',
    // Keep the browser's Host so the backend generates URLs (QR codes, logs viewer)
    // that point back to the frontend entrypoint instead of the internal backend port.
    changeOrigin: false,
    xfwd: true,
    ws: true,
    secure: false,
  });

  // AEGIS detection service (python -m aegis.server): REST, live WebSocket and MJPEG feeds
  app.use(
    '/aegis',
    createProxyMiddleware({
      target: 'http://localhost:8000',
      changeOrigin: true,
      ws: true,
      pathRewrite: { '^/aegis': '' },
    }),
  );
  app.use('/generate-qr', backendProxy);
  app.use('/logs', backendProxy);
  app.use('/get-ip', backendProxy);
  app.use('/signaling', backendProxy);
  // Do NOT proxy '/ws' - keep CRA HMR socket on the dev server.
  // Stale clients connecting to '/ws' should be updated to use '/signaling'.
};