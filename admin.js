(() => {
  const form = document.getElementById('upload');
  const title = document.getElementById('title');
  const filePicker = document.getElementById('file');
  const key = document.getElementById('key');
  const submit = document.getElementById('submit');
  const progress = document.getElementById('progress');
  const progressLabel = document.getElementById('progress-label');
  const status = document.getElementById('status');
  const view = document.getElementById('view');
  const directLimit = 64 * 1024 * 1024;
  const videoLimit = 256 * 1024 * 1024;
  let automaticTitle = '';

  function message(text, isError = false) {
    status.dataset.error = String(isError);
    status.textContent = text;
  }

  filePicker.addEventListener('change', () => {
    const file = filePicker.files[0];
    if (file && (!title.value.trim() || title.value === automaticTitle)) {
      automaticTitle = file.name.replace(/\.[^.]+$/, '').slice(0,100);
      title.value = automaticTitle;
    }
  });

  function setBusy(state) {
    [title, filePicker, key, submit].forEach((control) => { control.disabled = state; });
    progress.hidden = !state;
  }

  function send(method, path, secret, {headers = {}, body = null, onProgress, timeout = 60000} = {}) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open(method, window.voaApi(path));
      xhr.responseType = 'json';
      xhr.timeout = timeout;
      xhr.setRequestHeader('Authorization', 'Bearer ' + secret);
      for (const [name, value] of Object.entries(headers)) xhr.setRequestHeader(name, value);
      if (onProgress) xhr.upload.onprogress = (event) => onProgress(event.loaded);
      const fail = (text) => {
        const error = new Error(text);
        error.status = xhr.status;
        const retryAfter = xhr.getResponseHeader('Retry-After');
        if (retryAfter) {
          const seconds = Number(retryAfter);
          error.retryDelay = Number.isFinite(seconds) ? seconds * 1000 : Date.parse(retryAfter) - Date.now();
        }
        reject(error);
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) return resolve(xhr.response);
        fail(xhr.response?.error || ('上传失败（HTTP ' + xhr.status + '）。'));
      };
      xhr.onerror = () => fail('网络连接中断。');
      xhr.ontimeout = () => fail('上传请求超时。');
      xhr.send(body);
    });
  }

  async function withRetries(action, onRetry) {
    for (let attempt = 0; ; attempt++) {
      try {
        return await action();
      } catch (error) {
        const transient = [0, 408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524].includes(error.status);
        if (!transient || attempt >= 3) throw error;
        const delay = Math.min(60000, Math.max(750 * 2 ** attempt, error.retryDelay || 0));
        onRetry(attempt + 1);
        await new Promise(resolve => setTimeout(resolve, delay));
      }
    }
  }

  function showProgress(sent, total) {
    progress.max = total;
    progress.value = Math.min(sent, total);
    const percent = Math.floor(100 * progress.value / total);
    progressLabel.textContent = sent >= total ? '传输完成，正在保存…' : '文件传输 ' + percent + '%';
    progress.setAttribute('aria-valuetext', progressLabel.textContent);
  }

  async function uploadLargeVideo(file, headers, secret) {
    progressLabel.textContent = '正在准备分片上传…';
    const retryMessage = (attempt) => {
      progressLabel.textContent = '连接暂时中断，正在重试（' + attempt + '/3）…';
      progress.setAttribute('aria-valuetext', progressLabel.textContent);
    };
    const session = await withRetries(() => send('POST', '/api/uploads', secret, {headers}), retryMessage);
    if (!session?.id) throw new Error('服务器未返回上传编号，请重试。');
    const path = '/api/uploads/' + encodeURIComponent(session.id);
    try {
      const {partSize, partCount} = session;
      if (!Number.isSafeInteger(partSize) || partSize <= 0 || partCount !== Math.ceil(file.size / partSize)) {
        throw new Error('服务器返回的分片信息有误。');
      }
      const parts = [];
      for (let n = 1; n <= partCount; n++) {
        const start = (n - 1) * partSize;
        const part = file.slice(start, Math.min(start + partSize, file.size));
        const receipt = await withRetries(() => {
          showProgress(start, file.size);
          return send('PUT', path + '/parts/' + n, secret, {
            body: part,
            headers: {'Content-Type': 'application/octet-stream', 'X-Part-Size': String(part.size)},
            onProgress: sent => showProgress(start + Math.min(sent, part.size), file.size),
            timeout: 600000,
          });
        }, retryMessage);
        if (receipt?.partNumber !== n || typeof receipt.etag !== 'string' || !receipt.etag) {
          throw new Error('服务器未确认第 ' + n + ' 个分片。');
        }
        parts.push({partNumber: n, etag: receipt.etag});
        showProgress(start + part.size, file.size);
      }
      const result = await withRetries(() => send('POST', path + '/complete', secret, {
        body: JSON.stringify({parts}), headers: {'Content-Type': 'application/json'},
      }), retryMessage);
      if (!result?.item?.id) throw new Error('服务器未确认发布结果。');
      return result.item;
    } catch (error) {
      // Finalization can succeed even if the browser loses the response.
      const recovery = await send('DELETE', path, secret, {timeout: 15000}).catch(() => null);
      if (recovery?.item?.id) return recovery.item;
      throw error;
    }
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    view.hidden = true;
    progressLabel.textContent = '';
    message('');
    if (!form.reportValidity()) return;
    const file = filePicker.files[0];
    const name = title.value.trim();
    const secret = key.value.trim();
    if (!file || !name || !secret) return message('请填写展示标题、文件和作者上传密钥。', true);
    if (!/\.(mp4|webm|ply)$/i.test(file.name)) return message('请选择 MP4、WebM 或 PLY 文件。', true);
    if (!file.size) return message('文件为空，请重新选择。', true);
    const cloud = /\.ply$/i.test(file.name);
    if (file.size > (cloud ? directLimit : videoLimit)) {
      return message(cloud ? 'PLY 点云最大为 64 MiB。' : '视频最大为 256 MiB。', true);
    }
    setBusy(true);
    showProgress(0, file.size);
    try {
      const headers = {
        'X-Media-Filename': encodeURIComponent(file.name),
        'X-Media-Title': encodeURIComponent(name),
        'X-Media-Size': String(file.size),
      };
      let item;
      if (file.size > directLimit) {
        item = await uploadLargeVideo(file, headers, secret);
      } else {
        const result = await send('POST', '/api/media', secret, {
          headers: {...headers, 'Content-Type': 'application/octet-stream'},
          body: file, timeout: 0, onProgress: sent => showProgress(sent, file.size),
        });
        if (!result?.item?.id) throw new Error('服务器未确认发布结果。');
        item = result.item;
      }
      message('“' + name + '”已发布。');
      view.href = './?media=' + encodeURIComponent(item.id) + '#media';
      view.hidden = false;
      filePicker.value = '';
      title.value = '';
      automaticTitle = '';
    } catch (error) {
      message(error.message || '上传失败，请重试。', true);
    } finally {
      setBusy(false);
      progressLabel.textContent = '';
    }
  });
})();
