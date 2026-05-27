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
  app.use('/ws', backendProxy);
};