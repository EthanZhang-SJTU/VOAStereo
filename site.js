(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const wipe = byId('wipe');
  const compare = byId('compare');
  wipe.addEventListener('input', () => compare.style.setProperty('--split', wipe.value + '%'));

  const depthMethod = byId('method-select');
  depthMethod.addEventListener('change', () => {
    const label = depthMethod.selectedOptions[0].textContent;
    byId('depth-image').src = './assets/' + depthMethod.value + '.webp';
    byId('depth-image').alt = label + ' depth prediction';
    byId('depth-name').textContent = label;
  });

  const buttons = [...document.querySelectorAll('[data-view]')];
  const panels = { depth: byId('depth-panel'), video: byId('video-panel'), cloud: byId('cloud-panel') };
  const video = byId('project-video');
  const cloud = byId('cloud-mount');
  const cloudSelect = byId('cloud-select');
  const videoSelect = byId('video-select');
  const items = new Map();
  let view = new URLSearchParams(location.search).get('view') === 'video' ? 'video' : 'depth';
  let activeCloud = null;
  let disposeCloud = null;
  let activeVideo = null;
  let userSelected = false;
  let catalogLoaded = false;
  const projectFilm = {id: 'project-film', kind: 'video', title: 'VOAStereo project video · 720p', url: './media/VOAStereo_TIM.web.mp4'};

  function includeProjectFilm() {
    items.set(projectFilm.id, projectFilm);
    videoSelect.add(new Option(projectFilm.title, projectFilm.id));
  }

  function stopCloud() {
    if (disposeCloud) disposeCloud();
    activeCloud = null;
    disposeCloud = null;
    cloud.replaceChildren();
    cloud.hidden = true;
  }

  function updateCloud() {
    const item = items.get(cloudSelect.value);
    byId('cloud-stills').hidden = Boolean(item);
    byId('cloud-description').textContent = item ? 'Explore the uploaded point cloud in 3D.' : 'Two still views of the reconstructed object and pool floor.';
    if (!item) {
      stopCloud();
      return;
    }
    if (activeCloud === item.id) return;
    stopCloud();
    activeCloud = item.id;
    cloud.hidden = false;
    try {
      disposeCloud = window.showPointCloud(cloud, item.url);
    } catch {
      cloud.textContent = 'The 3D viewer could not start on this device.';
    }
  }

  function updateVideo() {
    const item = items.get(videoSelect.value);
    byId('video-message').textContent = item ? item.title : (catalogLoaded ? 'No videos have been published yet.' : 'The video library is loading.');
    video.hidden = !item;
    if (!item || activeVideo === item.id) return;
    activeVideo = item.id;
    video.src = item.url;
    video.setAttribute('aria-label', item.title);
  }
  video.addEventListener('error', () => {
    byId('video-message').textContent = 'This video could not be played on this device.';
  });

  function choose(next) {
    if (view === 'cloud' && next !== 'cloud') stopCloud();
    if (view === 'video' && next !== 'video') video.pause();
    view = next;
    for (const [key, panel] of Object.entries(panels)) panel.hidden = key !== view;
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.view === view));
    if (view === 'cloud') updateCloud();
    if (view === 'video') updateVideo();
  }
  buttons.forEach(button => button.addEventListener('click', () => {
    userSelected = true;
    choose(button.dataset.view);
  }));
  cloudSelect.addEventListener('change', updateCloud);
  videoSelect.addEventListener('change', updateVideo);

  async function readLibrary() {
    const retry = byId('retry');
    retry.disabled = true;
    try {
      const resp = await fetch(window.voaApi('/api/media'), { cache: 'no-store' });
      if (!resp.ok) throw new Error('Media list unavailable');
      const data = await resp.json();
      if (!Array.isArray(data.items)) throw new Error('Invalid media list');
      items.clear();
      videoSelect.replaceChildren();
      includeProjectFilm();
      cloudSelect.replaceChildren(new Option('Pool comparison · still', ''));
      for (const item of data.items) {
        if (!item || !['video','cloud'].includes(item.kind) || !item.id || !item.url) continue;
        item.url = window.voaApi(item.url);
        if (item.kind === 'video' && item.title === 'VOAStereo_TIM') item.title = 'VOAStereo project video · original 1080p';
        items.set(item.id, item);
        const target = item.kind === 'video' ? videoSelect : cloudSelect;
        target.add(new Option(item.title, item.id));
      }
      catalogLoaded = true;
      byId('load-error').hidden = true;
      byId('video-label').hidden = videoSelect.length < 2;
      byId('cloud-label').hidden = cloudSelect.length < 2;
      if (cloudSelect.length > 1) cloudSelect.selectedIndex = 1;
      const initial = items.get(new URLSearchParams(location.search).get('media'));
      if (initial && !userSelected) {
        (initial.kind === 'video' ? videoSelect : cloudSelect).value = initial.id;
        choose(initial.kind);
      } else {
        choose(view);
      }
    } catch {
      byId('load-error').hidden = false;
      if (view === 'video') updateVideo();
    } finally {
      retry.disabled = false;
    }
  }
  byId('retry').addEventListener('click', readLibrary);
  includeProjectFilm();
  choose(view);
  readLibrary();
})();
