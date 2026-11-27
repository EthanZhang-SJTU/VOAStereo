(() => {
  const origin = location.origin === 'https://ethanzhang-sjtu.github.io'
    ? 'https://voastereo.primedawn5.chatgpt.site'
    : location.origin;
  window.voaApi = path => {
    const url = new URL(path, origin);
    if (url.origin !== origin || !url.pathname.startsWith('/api/')) {
      throw new Error('Invalid media service URL');
    }
    return url.href;
  };
})();
