/* PLY point cloud viewer. This file also runs as the decoding worker. */
(() => {
  'use strict';
  const maxBytes = 64 * 1024 * 1024;
  const maxPoints = 160000;
  const scalar = {};
  for (const [names, bytes, getter] of [
    ['char int8', 1, 'getInt8'], ['uchar uint8', 1, 'getUint8'],
    ['short int16', 2, 'getInt16'], ['ushort uint16', 2, 'getUint16'],
    ['int int32', 4, 'getInt32'], ['uint uint32', 4, 'getUint32'],
    ['float float32', 4, 'getFloat32'], ['double float64', 8, 'getFloat64']
  ]) {
    for (const name of names.split(' ')) scalar[name] = {bytes, getter};
  }

  function readHeader(bytes) {
    const decoder = new TextDecoder();
    const elements = [];
    let format;
    let element;
    let start = 0;
    for (let i = 0; i < Math.min(bytes.length, 65536); i++) {
      if (bytes[i] !== 10 && bytes[i] !== 13) continue;
      const line = decoder.decode(bytes.subarray(start, i)).trim();
      if (start === 0 && line !== 'ply') throw Error('This file does not have a PLY header.');
      if (bytes[i] === 13 && bytes[i + 1] === 10) i++;
      start = i + 1;
      const [tag, ...args] = line.split(/\s+/);
      if (tag === 'format') {
        format = args[0];
        if (!['ascii', 'binary_little_endian', 'binary_big_endian'].includes(format) || args[1] !== '1.0') {
          throw Error('Use PLY 1.0 in ASCII or binary format.');
        }
      } else if (tag === 'element') {
        const count = Number(args[1]);
        if (!Number.isSafeInteger(count) || count < 0) throw Error('Invalid PLY element count.');
        element = {name: args[0], count, props: []};
        elements.push(element);
      } else if (tag === 'property') {
        if (!element) throw Error('A PLY property is missing its element.');
        const list = args[0] === 'list';
        const type = list ? args[2] : args[0];
        const name = list ? args[3] : args[1];
        const countType = list ? args[1] : null;
        if (!Object.hasOwn(scalar, type) || (list && !Object.hasOwn(scalar, countType)) || !name) {
          throw Error('This PLY uses an unsupported property type.');
        }
        element.props.push({name, type, countType});
      } else if (tag === 'end_header') {
        const index = elements.findIndex(e => e.name === 'vertex');
        if (!format || index < 0 || !elements[index].count) throw Error('The PLY contains no vertices.');
        return {format, elements: elements.slice(0, index + 1), start};
      }
    }
    throw Error('The PLY header is incomplete or too large.');
  }

  function decode(buffer, bounds) {
    const bytes = new Uint8Array(buffer);
    if (bytes[0] !== 112 || bytes[1] !== 108 || bytes[2] !== 121) throw Error('Expected a PLY point cloud.');
    const {format, elements, start} = readHeader(bytes);
    const vertex = elements[elements.length - 1];
    const indices = [];
    for (const names of [['x'], ['y'], ['z'], ['red','r','diffuse_red'], ['green','g','diffuse_green'], ['blue','b','diffuse_blue']]) {
      indices.push(vertex.props.findIndex(p => !p.countType && names.includes(p.name.toLowerCase())));
    }
    if (indices.slice(0, 3).some(i => i < 0)) throw Error('Vertices must include scalar x, y and z coordinates.');
    const hasColor = indices.slice(3).every(i => i >= 0);
    const capacity = Math.min(maxPoints, vertex.count);
    const positions = new Float64Array(capacity * 3);
    const rgb = hasColor ? new Float32Array(capacity * 3) : null;
    let count = 0;
    let peakColor = 0;
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    function add(values) {
      const xyz = indices.slice(0, 3).map(i => values[i]);
      if (!xyz.every(Number.isFinite)) return;
      for (let axis = 0; axis < 3; axis++) {
        positions[count * 3 + axis] = xyz[axis];
        low[axis] = Math.min(low[axis], xyz[axis]);
        high[axis] = Math.max(high[axis], xyz[axis]);
        if (rgb) {
          const c = Number(values[indices[axis + 3]]);
          rgb[count * 3 + axis] = Number.isFinite(c) ? c : 0;
          peakColor = Math.max(peakColor, rgb[count * 3 + axis]);
        }
      }
      count++;
    }
    const little = format === 'binary_little_endian';
    const view = new DataView(buffer);
    let offset = start;
    function requireBytes(n) {
      if (!Number.isSafeInteger(n) || n < 0 || offset + n > bytes.length) throw Error('The PLY data is incomplete.');
    }
    function number(type) {
      const {bytes:size, getter} = scalar[type];
      requireBytes(size);
      const value = view[getter](offset, little);
      offset += size;
      return value;
    }
    const decoder = new TextDecoder();
    for (const element of elements) {
      const isVertex = element === vertex;
      const fixed = element.props.every(p => !p.countType);
      const stride = fixed ? element.props.reduce((sum, p) => sum + scalar[p.type].bytes, 0) : 0;
      if (!element.props.length && element.count) throw Error('A PLY element has no properties.');
      if (format !== 'ascii' && fixed) requireBytes(stride * element.count);
      let sampled = 0;
      let next = 0;
      for (let row = 0; row < element.count; row++) {
        const wanted = isVertex && row === next;
        if (wanted) next = Math.floor(++sampled * vertex.count / capacity);
        if (format === 'ascii') {
          while (offset < bytes.length && bytes[offset] <= 32) offset++;
          if (offset >= bytes.length) throw Error('The PLY data is incomplete.');
          const lineStart = offset;
          while (offset < bytes.length && bytes[offset] !== 10 && bytes[offset] !== 13) offset++;
          if (!wanted) continue;
          const fields = decoder.decode(bytes.subarray(lineStart, offset)).trim().split(/\s+/);
          let column = 0;
          const values = element.props.map(p => {
            if (!p.countType) return Number(fields[column++]);
            const length = Number(fields[column++]);
            if (!Number.isSafeInteger(length) || length < 0) throw Error('Invalid PLY list length.');
            column += length;
            return 0;
          });
          if (column > fields.length) throw Error('A PLY vertex is missing properties.');
          add(values);
        } else if (!wanted && fixed) {
          offset += stride;
        } else {
          const values = [];
          for (const p of element.props) {
            if (p.countType) {
              const n = number(p.countType);
              const length = n * scalar[p.type].bytes;
              if (!Number.isSafeInteger(n) || n < 0) throw Error('Invalid PLY list length.');
              requireBytes(length);
              offset += length;
              values.push(0);
            } else {
              values.push(number(p.type));
            }
          }
          if (wanted) add(values);
        }
      }
    }
    if (!count) throw Error('No finite XYZ coordinates are available to display.');
    const useSharedBounds = Array.isArray(bounds?.center) && bounds.center.length === 3
      && bounds.center.every(Number.isFinite) && Number.isFinite(bounds.radius) && bounds.radius > 0;
    const center = useSharedBounds ? bounds.center : high.map((v, i) => (v + low[i]) / 2);
    const radius = useSharedBounds ? bounds.radius : Math.hypot(...high.map((v, i) => (v - low[i]) / 2)) || 1;
    const extent = Math.max(1, Math.hypot(...high.map((v, i) =>
      Math.max(Math.abs(v - center[i]), Math.abs(low[i] - center[i])))) / radius);
    const points = new Float32Array(count * 3);
    const colors = new Uint8Array(count * 3);
    const colorMax = indices.slice(3).map(i => {
      const type = vertex.props[i]?.type;
      if (type === 'uint16' || type === 'ushort') return 65535;
      if (['float','float32','double','float64'].includes(type) && peakColor <= 1) return 1;
      return 255;
    });
    for (let i = 0; i < count; i++) {
      const k = i * 3;
      for (let a = 0; a < 3; a++) points[k+a] = (positions[k+a]-center[a]) / radius;
      const t = (points[k+2]+1)/2;
      for (let a = 0; a < 3; a++) {
        const v = rgb ? 255*rgb[k+a]/colorMax[a] : [95+100*t,180+55*t,209+36*t][a];
        colors[k+a] = Math.round(Math.max(0,Math.min(255,v)));
      }
    }
    return {points, colors, total:vertex.count, extent};
  }

  if (typeof document === 'undefined') {
    self.onmessage = async event => {
      try {
        const {url, bounds} = typeof event.data === 'string' ? {url:event.data} : event.data;
        const response = await fetch(url);
        if (!response.ok) throw Error('The point cloud could not be downloaded.');
        if (Number(response.headers.get('content-length')) > maxBytes) throw Error('Maximum PLY size is 64 MiB.');
        const reader = response.body.getReader();
        const chunks = [];
        let length = 0;
        while (true) {
          const {done, value} = await reader.read();
          if (done) break;
          length += value.byteLength;
          if (length > maxBytes) {
            await reader.cancel();
            throw Error('Maximum PLY size is 64 MiB.');
          }
          chunks.push(value);
        }
        const data = new Uint8Array(length);
        let cursor = 0;
        for (const chunk of chunks) { data.set(chunk, cursor); cursor += chunk.length; }
        const cloud = decode(data.buffer, bounds);
        self.postMessage(cloud, [cloud.points.buffer, cloud.colors.buffer]);
      } catch (error) { self.postMessage({error: error.message || 'Unable to open this point cloud.'}); }
    };
    return;
  }

  const scriptURL = document.currentScript?.src || '/viewer.js';
  window.showPointCloud = function (container, url, options = {}) {
    const root = document.createElement('div');
    const canvas = document.createElement('canvas');
    const status = document.createElement('div');
    const tools = document.createElement('div');
    const hint = document.createElement('small');
    root.style.cssText = 'background:#092731;color:#e2f4f3;width:100%;text-align:left;border-radius:8px;overflow:hidden';
    canvas.style.cssText = 'display:block;width:100%;height:clamp(240px,52vw,520px);touch-action:none;cursor:grab;background:#092731';
    tools.style.cssText = 'display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px 14px';
    status.style.cssText = 'padding:6px 14px 12px;font-size:14px';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label','Point cloud. Drag or use arrow keys to rotate, plus or minus to zoom, and 0 to reset.');
    hint.textContent = 'Drag to rotate · Scroll or pinch to zoom';
    status.setAttribute('role','status');
    status.textContent = 'Loading point cloud…';
    root.append(canvas,tools,status);
    container.replaceChildren(root);
    const camera = options.camera || {yaw:0, pitch:0, zoom:1};
    let cloud, draw, release = () => {}, frame = 0, disposed = false, worker;
    const inputs = new AbortController();
    const listen = (target, type, handler, opts={}) => target.addEventListener(type,handler,{...opts,signal:inputs.signal});
    function invalidate() {
      if (!draw || frame || disposed) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        const dpr = Math.min(devicePixelRatio || 1, 2);
        const w = Math.max(1,Math.round(canvas.clientWidth*dpr));
        const h = Math.max(1,Math.round(canvas.clientHeight*dpr));
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
        draw(w,h,Math.cos(camera.yaw),Math.sin(camera.yaw),Math.cos(camera.pitch),Math.sin(camera.pitch),camera.zoom,dpr);
      });
    }
    function scale(factor) { camera.zoom=Math.max(0.025,Math.min(15,camera.zoom*factor)); invalidate(); }
    function rotate(x,y) { camera.yaw+=x; camera.pitch+=y; invalidate(); }
    function reset() { Object.assign(camera,{yaw:0,pitch:0,zoom:1}); invalidate(); }
    for (const [label, action] of [['Zoom in',()=>scale(1.25)],['Zoom out',()=>scale(0.8)],['Reset view',reset]]) {
      const button = document.createElement('button');
      button.type='button'; button.textContent=label;
      button.style.cssText='border:1px solid #688d93;background:transparent;color:#ecf6f6;border-radius:5px;padding:7px 10px;font:inherit;font-size:14px;cursor:pointer';
      listen(button,'click',action); tools.append(button);
    }
    tools.append(hint);
    const pointers = new Map();
    const distance = () => {
      const a=Array.from(pointers.values());
      return a.length===2 ? Math.hypot(a[0].x-a[1].x,a[0].y-a[1].y) : 0;
    };
    listen(canvas,'pointerdown',e=>{
      if (e.button!==0) return;
      canvas.focus({preventScroll:true}); canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor='grabbing'; pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
    });
    listen(canvas,'pointermove',e=>{
      const prev=pointers.get(e.pointerId);
      if (!prev) return;
      const oldDist=distance();
      pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
      if (pointers.size===1) rotate((e.clientX-prev.x)*0.009,(e.clientY-prev.y)*0.009);
      else if (oldDist>0) scale(distance()/oldDist);
    });
    const end = e=>{ pointers.delete(e.pointerId); if (!pointers.size) canvas.style.cursor='grab'; };
    listen(canvas,'lostpointercapture',end); listen(canvas,'pointerup',end); listen(canvas,'pointercancel',end);
    listen(canvas,'wheel', e=>{
      e.preventDefault();
      const delta=e.deltaY*(e.deltaMode===1?16:(e.deltaMode===2?canvas.clientHeight:1));
      scale(Math.exp(-Math.max(-250,Math.min(250,delta))*0.0025));
    },{passive:false});
    const keys = {ArrowLeft:()=>rotate(-0.12,0),ArrowRight:()=>rotate(0.12,0),ArrowUp:()=>rotate(0,-0.12),
      ArrowDown:()=>rotate(0,0.12),'+':()=>scale(1.25),'=':()=>scale(1.25),'-':()=>scale(0.8),'0':reset};
    listen(canvas,'keydown',e=>{ if (Object.hasOwn(keys,e.key)) { e.preventDefault();keys[e.key](); } });
    const resize = new ResizeObserver(invalidate); resize.observe(canvas);
    function error(message) { status.textContent=message; }
    function ready(data) {
      cloud=data;
      const gl=canvas.getContext('webgl',{alpha:false,antialias:false});
      if (gl) {
        const resources=[];
        function shader(type, source) {
          const s=gl.createShader(type); resources.push(()=>gl.deleteShader(s)); gl.shaderSource(s,source); gl.compileShader(s);
          if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error('The graphics driver cannot compile the point cloud shader.');
          return s;
        }
        const program=gl.createProgram();
        resources.push(()=>gl.deleteProgram(program));
        release=()=>{ resources.reverse().forEach(remove=>remove()); gl.getExtension('WEBGL_lose_context')?.loseContext(); };
        gl.attachShader(program,shader(gl.VERTEX_SHADER,`attribute vec3 pos, rgb; uniform vec4 rotation; uniform vec3 screen; uniform float depthScale; varying vec3 color;
          void main(){float x=rotation.x*pos.x+rotation.y*pos.z;float z=rotation.x*pos.z-rotation.y*pos.x;
          float y=rotation.z*pos.y-rotation.w*z;z=rotation.w*pos.y+rotation.z*z;
          gl_Position=vec4(x*screen.x,-y*screen.y,z*depthScale,1.0); gl_PointSize=screen.z; color=rgb;}`));
        gl.attachShader(program,shader(gl.FRAGMENT_SHADER,'precision mediump float; varying vec3 color; void main(){gl_FragColor=vec4(color,1.0);}'));
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error('The point cloud shader could not start.');
        gl.useProgram(program);
        gl.uniform1f(gl.getUniformLocation(program,'depthScale'),0.95/cloud.extent);
        for (const [name,array,type,normalized] of [['pos',cloud.points,gl.FLOAT,false],['rgb',cloud.colors,gl.UNSIGNED_BYTE,true]]) {
          const buffer=gl.createBuffer(); resources.push(()=>gl.deleteBuffer(buffer)); gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
          gl.bufferData(gl.ARRAY_BUFFER,array,gl.STATIC_DRAW);
          const loc=gl.getAttribLocation(program,name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,3,type,normalized,0,0);
        }
        const rotation=gl.getUniformLocation(program,'rotation'),screen=gl.getUniformLocation(program,'screen');
        gl.clearColor(0.035,0.15,0.19,1); gl.enable(gl.DEPTH_TEST);
        draw=(w,h,cy,sy,cp,sp,k,dpr)=>{
          const s=Math.min(w,h)*k*0.95;
          gl.viewport(0,0,w,h); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
          gl.uniform4f(rotation,cy,sy,cp,sp); gl.uniform3f(screen,s/w,s/h,Math.min(5,dpr*1.65*Math.sqrt(k)));
          gl.drawArrays(gl.POINTS,0,cloud.points.length/3);
        };
      } else {
        const ctx=canvas.getContext('2d');
        if (!ctx) throw Error('This browser cannot display the point cloud.');
        const count=cloud.points.length/3, step=Math.max(1,Math.ceil(count/30000));
        draw=(w,h,cy,sy,cp,sp,k,dpr)=>{
          ctx.fillStyle='#092731'; ctx.fillRect(0,0,w,h);
          const s=Math.min(w,h)*0.475*k;
          const size=Math.max(1,dpr*1.6*Math.sqrt(k));
          for (let i=0;i<count;i+=step) {
            const j=i*3,p=cloud.points,c=cloud.colors;
            const x=cy*p[j]+sy*p[j+2], z=cy*p[j+2]-sy*p[j], y=cp*p[j+1]-sp*z;
            ctx.fillStyle='rgb('+c[j]+','+c[j+1]+','+c[j+2]+')';
            ctx.fillRect(w/2+x*s,h/2+y*s,size,size);
          }
        };
      }
      const count=cloud.points.length/3;
      const displayed=gl ? count : Math.ceil(count / Math.max(1,Math.ceil(count/30000)));
      const suffix=displayed === 1 ? ' point' : ' points';
      status.textContent=displayed.toLocaleString()+(displayed===cloud.total?suffix:' of '+cloud.total.toLocaleString()+' points displayed');
      invalidate();
    }
    try {
      worker=new Worker(scriptURL);
      worker.onmessage=e=>{
        if (disposed) return;
        worker.terminate();
        if (e.data.error) { error(e.data.error); return; }
        try { ready(e.data); } catch (e) { error(e.message); }
      };
      worker.onerror=()=>{ worker.terminate(); if (!disposed) error('The point cloud reader could not start.'); };
      worker.postMessage({url:new URL(url,document.baseURI).href, bounds:options.bounds});
    } catch (e) { error('This browser could not open the point cloud reader.'); }
    return () => {
      if (disposed) return;
      disposed=true; worker?.terminate(); resize.disconnect(); inputs.abort(); cancelAnimationFrame(frame);
      release(); draw=null; cloud=null; root.remove();
    };
  };
})();
