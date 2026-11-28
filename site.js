(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const query = new URLSearchParams(location.search);
  const githubPages = location.hostname === 'ethanzhang-sjtu.github.io';
  const mediaURL = path => path.startsWith('/api/') ? window.voaApi(path) : new URL(path, document.baseURI).href;
  const movie = byId('project-video');
  const videoSelect = byId('video-select'), cloudSelect = byId('cloud-select'), methodSelect = byId('method-select');
  const paperAssets = new URL('./assets/paper/', document.baseURI).href;
  let catalog = {clouds:[], depth:{methods:[]}}, uploads = [], videos = [], clouds = [];
  let view = ['depth','cloud'].includes(query.get('view')) ? query.get('view') : 'observation';
  let pendingId = query.get('media'), comparisonLoaded = false, libraryFailed = false, comparisonFailed = false;
  let chosenVideoId = null, movieId = null, sources = [], currentSource = '';
  let selectedCloud = null, disposeCloud = null;
  const sharedCamera = {yaw:0, pitch:0, zoom:1};

  byId('wipe').addEventListener('input', event => byId('compare').style.setProperty('--split', event.target.value + '%'));

  function setImage(id, source) {
    const image = byId(id);
    if (!source) image.removeAttribute('src');
    else if (image.getAttribute('src') !== source) image.src = source;
  }

  function paperPanel(source) {
    return typeof source === 'string' && new URL(source, document.baseURI).href.startsWith(paperAssets);
  }

  function updateWipe() {
    const optical = byId('wipe-input'), depth = byId('wipe-depth');
    const images = [optical, depth];
    const ready = images.every(image => image.complete && image.naturalWidth > 0);
    byId('paper-wipe').hidden = !ready;
    byId('wipe-error').hidden = !images.some(image => image.hasAttribute('src') && image.complete && !image.naturalWidth);
    if (ready) byId('compare').style.aspectRatio = optical.naturalWidth + ' / ' + optical.naturalHeight;
  }
  for (const image of [byId('wipe-input'), byId('wipe-depth')]) {
    image.addEventListener('load', updateWipe);
    image.addEventListener('error', updateWipe);
  }

  function setOptions(select, rows) {
    const previous = select.value;
    select.replaceChildren(...rows.map(row => new Option(row.label, row.id)));
    const selected = rows.find(row => row.id === previous || row.mediaId === previous);
    if (selected) select.value = selected.id;
  }

  function showDepth() {
    const row = catalog.depth.methods.find(entry => entry.id === methodSelect.value);
    if (!row) return;
    setImage('depth-image', row.image);
    byId('depth-image').alt = row.label + ' depth panel from the paper';
    byId('depth-name').textContent = row.label;
    byId('depth-method-note').textContent = [catalog.depth.note, catalog.depth.variantNote, row.note].filter(Boolean).join(' ');
  }
  methodSelect.addEventListener('change', showDepth);

  function showCaptureFigures(figures) {
    const panel = byId('observation-panel');
    panel.querySelector('.capture-figures')?.remove();
    if (!figures?.length) return;
    const grid = document.createElement('div');
    grid.className = 'capture-figures';
    panel.append(grid);
    for (const row of figures || []) {
      if (!row.image) continue;
      const figure = document.createElement('figure'), link = document.createElement('a');
      const image = document.createElement('img'), caption = document.createElement('figcaption');
      figure.className = 'capture-extra';
      if (row.id) figure.id = row.id;
      link.href = row.image;
      image.src = row.image;
      image.alt = row.alt || row.caption || '';
      image.loading = 'lazy';
      caption.textContent = row.caption || '';
      link.append(image); figure.append(link, caption); grid.append(figure);
    }
  }

  function showComparison() {
    const {depth, capture} = catalog;
    byId('scene-name').textContent = typeof catalog.scene === 'string' ? catalog.scene : '';
    byId('capture-views').hidden = !capture;
    if (capture) {
      for (const key of ['real','simulation','overlay']) {
        byId('capture-' + key).closest('figure').hidden = !capture[key];
        setImage('capture-' + key, capture[key]);
        const link = byId('capture-' + key + '-link');
        if (capture[key]) link.href = capture[key]; else link.removeAttribute('href');
      }
      const caption = (capture.caption || '').trim();
      byId('capture-note').textContent = caption;
      byId('capture-note').hidden = !caption;
      showCaptureFigures(capture.figures);
    }
    setImage('depth-reference', depth.reference);
    byId('depth-reference-label').textContent = depth.referenceLabel || 'Reference depth';
    const ours = depth.methods.find(row => row.id.toLowerCase() === 'voastereo');
    setImage('wipe-input', depth.input);
    setImage('wipe-depth', ours?.image);
    updateWipe();
    const previousMethod = methodSelect.value;
    setOptions(methodSelect, depth.methods);
    if (ours && !depth.methods.some(row => row.id === previousMethod)) methodSelect.value = ours.id;
    byId('paper-depth-grid').hidden = !depth.reference || !depth.methods.length;
    byId('depth-select-label').hidden = !depth.methods.length;
    showDepth();
    byId('depth-note').textContent = depth.scaleNote || '';
    byId('depth-scale-image').hidden = !depth.scaleImage;
    setImage('depth-scale-image', depth.scaleImage);
    byId('depth-scale').hidden = !depth.scaleImage && !depth.scaleNote;
  }

  function normalize(text) {
    return String(text || '').toLowerCase().replace(/\.ply$/i, '').replace(/[^a-z0-9]/g, '');
  }

  function isKnownCloud(row, item) {
    if (row.mediaId === item.id) return true;
    const names = row.mediaId ? row.aliases || [] : [row.label, ...(row.aliases || [])];
    return names.some(value => normalize(value) === normalize(item.title));
  }

  function buildVideos() {
    const feature = catalog.video;
    const id = feature?.mediaId;
    const superseded = new Set(feature?.supersedes || []);
    const available = comparisonLoaded ? uploads.filter(item => item.kind === 'video') : [];
    videos = available.filter(item => item.id !== id && !superseded.has(item.id))
      .map(item => ({id:item.id, label:item.title, original:item.url}));
    if (id) videos.unshift({id, label:feature.title || 'Project video', featured:true,
      original:feature.original || '/api/media/' + encodeURIComponent(id)});

    const archiveId = [pendingId, chosenVideoId].find(value => superseded.has(value));
    if (archiveId) {
      const archived = available.find(item => item.id === archiveId);
      videos.push({id:archiveId, label:archived?.title || 'Archived project video',
        original:archived?.url || '/api/media/' + encodeURIComponent(archiveId)});
    }
    setOptions(videoSelect, videos);
    // An archived link can play its original file without advertising it in the menu.
    if (archiveId) {
      const option = videoSelect.options[videos.length - 1];
      option.hidden = true; option.disabled = true;
    }
    const selected = videos.find(row => row.id === chosenVideoId);
    if (selected || id) videoSelect.value = selected?.id || id;
    else videoSelect.selectedIndex = -1;
    byId('video-label').hidden = id ? videos.length < 2 : !videos.length;
  }

  function buildLibrary() {
    buildVideos();
    const curated = (catalog.clouds || []).filter(row => row.id && row.label && row.preview);
    clouds = curated.map(row => ({...row, curated:true}));
    for (const item of uploads) {
      if (item.kind !== 'cloud') continue;
      const match = clouds.find(row => row.mediaId === item.id) || clouds.find(row => row.curated && isKnownCloud(row, item));
      if (match) {
        match.uploadIds = [...(match.uploadIds || []), item.id];
        match.serverURL = item.url;
      } else {
        clouds.push({id:item.id, label:item.title, preview:item.url, original:item.url});
      }
    }
    setOptions(cloudSelect, clouds);
    byId('cloud-label').hidden = !clouds.length;
    if (pendingId && comparisonLoaded) {
      const video = videos.find(row => row.id === pendingId);
      const cloud = clouds.find(row => row.id === pendingId || row.mediaId === pendingId || row.uploadIds?.includes(pendingId));
      if (video) { chosenVideoId = video.id; videoSelect.value = video.id; scrollToSection('video'); pendingId = null; }
      if (cloud) { cloudSelect.value = cloud.id; view = 'cloud'; scrollToSection('media'); pendingId = null; }
    }
    showVideo();
    showTab();
  }

  function scrollToSection(id) {
    requestAnimationFrame(() => byId(id).scrollIntoView({behavior:'instant', block:'start'}));
  }

  function showVideo() {
    const row = videos.find(entry => entry.id === videoSelect.value);
    const link = byId('video-original');
    const message = byId('video-message');
    if (!row) {
      if (movieId) {
        movieId = null; sources = []; currentSource = '';
        movie.removeAttribute('src'); movie.removeAttribute('poster'); movie.load();
      }
      link.hidden = true;
      message.textContent = !comparisonLoaded ? 'Loading project video…' : videos.length
        ? 'Select an uploaded video to play.' : 'The project video is unavailable. Retry loading the media below.';
      return;
    }
    const originals = mediaURL(row.original);
    const candidates = [];
    if (row.featured && githubPages && catalog.video.pagesSrc) candidates.push(mediaURL(catalog.video.pagesSrc));
    candidates.push(originals);
    sources = [...new Set(candidates)];
    link.href = originals; link.hidden = false;
    movie.setAttribute('aria-label', row.label);
    if (row.featured && catalog.video?.poster) movie.poster = catalog.video.poster;
    else movie.removeAttribute('poster');
    if (movieId === row.id && sources.includes(currentSource)) {
      if (!movie.error) message.textContent = row.label;
      return;
    }
    movieId = row.id;
    message.textContent = row.label;
    currentSource = sources[0];
    movie.src = currentSource;
  }
  movie.addEventListener('error', () => {
    if (!movieId) return;
    const index = sources.indexOf(currentSource);
    if (index >= 0 && index + 1 < sources.length) {
      currentSource = sources[index + 1];
      movie.src = currentSource;
    } else {
      byId('video-message').textContent = 'This video could not be played. The original file is available here.';
    }
  });
  videoSelect.addEventListener('change', () => { pendingId = null; chosenVideoId = videoSelect.value; showVideo(); });

  function stopCloud() {
    if (disposeCloud) disposeCloud();
    disposeCloud = null;
    selectedCloud = null;
    byId('cloud-mount').hidden = true;
  }

  function showCloud() {
    const row = clouds.find(entry => entry.id === cloudSelect.value);
    const mount = byId('cloud-mount'), link = byId('cloud-file');
    byId('cloud-stills').hidden = Boolean(row);
    link.hidden = !row;
    byId('cloud-method-note').textContent = row?.note || '';
    const description = byId('cloud-description');
    if (!row) {
      stopCloud();
      description.textContent = 'Still views of the pool reference and VOAStereo reconstruction.';
      return;
    }
    const source = mediaURL(row.preview);
    link.href = githubPages && row.curated ? source : mediaURL(row.original || row.serverURL || row.preview);
    description.textContent = row.curated && catalog.cloudFrame
      ? 'These reconstructions share a coordinate frame and scale. Rotate or zoom, then switch methods to keep the same view.'
      : 'Drag to rotate, or scroll and pinch to zoom.';
    if (selectedCloud === source) return;
    stopCloud();
    selectedCloud = source;
    mount.hidden = false;
    const options = row.curated ? {camera:sharedCamera, bounds:catalog.cloudFrame} : {};
    try {
      disposeCloud = window.showPointCloud(mount, source, options);
    } catch {
      mount.textContent = 'The 3D viewer could not start on this device. Open the original PLY below.';
    }
  }
  cloudSelect.addEventListener('change', () => { pendingId = null; showCloud(); });

  function showTab() {
    for (const key of ['observation','depth','cloud']) byId(key + '-panel').hidden = key !== view;
    for (const button of document.querySelectorAll('[data-view]')) {
      button.setAttribute('aria-pressed', String(button.dataset.view === view));
    }
    if (view === 'cloud') showCloud(); else stopCloud();
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.addEventListener('click', () => { pendingId = null; view = button.dataset.view; showTab(); });
  }

  function followFigureHash() {
    if (pendingId || !location.hash) return;
    const target = byId(location.hash.slice(1));
    const panel = target?.closest('.result-panel');
    if (!panel) return;
    view = panel.id.replace('-panel', '');
    showTab(); scrollToSection(target.id);
  }
  window.addEventListener('hashchange', followFigureHash);

  const animation = [byId('baseline-animation'), byId('voas-animation')];
  const toggle = byId('animation-play'), restart = byId('animation-restart');
  animation.forEach(clip => { clip.controls = false; });
  let animationGeneration = 0;
  function pauseAnimation() {
    animationGeneration++;
    animation.forEach(clip => clip.pause());
    toggle.textContent = 'Play both'; toggle.setAttribute('aria-pressed', 'false');
  }
  async function playAnimation(fromStart) {
    const generation = ++animationGeneration;
    if (fromStart) animation.forEach(clip => { clip.currentTime = 0; });
    byId('animation-status').textContent = '';
    toggle.textContent = 'Pause both'; toggle.setAttribute('aria-pressed', 'true');
    try {
      await Promise.all(animation.map(clip => clip.play()));
    } catch {
      if (generation !== animationGeneration) return;
      pauseAnimation();
      byId('animation-status').textContent = 'Playback is unavailable. Open either original GIF below.';
    }
  }
  toggle.addEventListener('click', () => {
    if (toggle.getAttribute('aria-pressed') === 'true') pauseAnimation(); else playAnimation(false);
  });
  restart.addEventListener('click', () => playAnimation(true));

  function loadNotice() {
    byId('load-error').hidden = !comparisonFailed && !libraryFailed;
    byId('load-error-text').textContent = comparisonFailed ? 'Comparison data could not be loaded.' : 'Uploaded media could not be loaded.';
  }
  async function readComparison() {
    try {
      const response = await fetch('./assets/comparison.json', {cache:'no-cache'});
      if (!response.ok) throw Error();
      const result = await response.json();
      const depth = result.depth;
      if (!Array.isArray(depth?.methods) || !depth.methods.length || !paperPanel(depth.input) || !paperPanel(depth.reference)
        || !depth.methods.every(row => row.id && row.label && paperPanel(row.image))
        || (depth.scaleImage && !paperPanel(depth.scaleImage))) throw Error();
      catalog = result;
      showComparison();
      comparisonFailed = false;
    } catch { comparisonFailed = true; }
    comparisonLoaded = true;
    buildLibrary(); loadNotice(); followFigureHash();
  }
  async function readUploads() {
    try {
      const response = await fetch(window.voaApi('/api/media'), {cache:'no-store'});
      if (!response.ok) throw Error();
      const result = await response.json();
      if (!Array.isArray(result.items)) throw Error();
      uploads = result.items.filter(row => row && ['video','cloud'].includes(row.kind) && row.id && row.url);
      libraryFailed = false;
    } catch { libraryFailed = true; }
    buildLibrary(); loadNotice();
  }
  byId('retry').addEventListener('click', async event => {
    const button = event.currentTarget;
    button.disabled = true;
    await Promise.all([comparisonFailed && readComparison(), libraryFailed && readUploads()]);
    button.disabled = false;
  });

  buildLibrary();
  if (query.get('view') === 'video' && !pendingId) scrollToSection('video');
  readComparison(); readUploads();
})();
