var Ye=class{dims=[];paddedDims=[];layout="x";dataType="Float32";getByteSize(){let t=1;for(let r of this.paddedDims)t*=r;return this.dataType==="Float32"?t*=4:this.dataType==="Float16"&&(t*=2),t}},qe=class{desc;data;constructor(t,r){this.desc=t,this.data=r}},Ve=class{_view;offset=0;constructor(t){this._view=t}read(t){let r=this._view,e=this.offset;switch(this.offset+=t,t){case 1:return r.getUint8(e);case 2:return r.getUint16(e,!0);case 4:return r.getUint32(e,!0);case 8:return Number(r.getBigUint64(e,!0));default:throw new Error("unsupported read size")}}};function zr(o){let t=new Uint8Array(o),r=new Ve(new DataView(o));if(r.read(2)!==16855)throw new Error("invalid or corrupted weights blob");let n=r.read(1),i=r.read(1);if(n!==2)throw new Error("unsupported weights blob version");let a=r.read(8);r.offset=a;let u=r.read(4),s=new Map;for(let l=0;l<u;++l){let p=new Ye,c=r.read(2),d=new TextDecoder().decode(t.subarray(r.offset,r.offset+c));r.offset+=c;let f=r.read(1);for(let g=0;g<f;++g)p.dims.push(r.read(4));p.paddedDims=[...p.dims],new TextDecoder().decode(t.subarray(r.offset,r.offset+f))==="oihw"&&(p.layout="oihw"),r.offset+=f;let m=String.fromCharCode(r.read(1));if(m==="f")p.dataType="Float32";else if(m==="h")p.dataType="Float16";else throw new Error("invalid tensor data type");let x=r.read(8),b=t.slice(x,x+p.getByteSize());s.set(d,new qe(p,b))}return s}function nn(o,t){return o.channels===t.channels}var se=8,yt=class{autoUpdateOutputBuffer=!0;_label;_device;_outputBuffers={};_pipeline;_bindGroups=[];_needsUpdatePipeline=!0;_needsResizeBuffer=!0;_inputs=[];_outputs=[];_uniforms=[];_uniformBuffers={};_width=10;_height=10;_execWidth;_execHeight;_csCode="";_csMain;_csDefine;_groupOffsets={inputs:0,uniforms:1,outputs:2};constructor(t,r,e){this._label=t,this._device=r,this._csMain=e.csMain,this._csDefine=e.csDefine,this._inputs=e.inputs,this._outputs=e.outputs,this._uniforms=e.uniforms,this.autoUpdateOutputBuffer=e.autoUpdateOutputBuffer??!0,e.uniforms.forEach(n=>{this._uniformBuffers[n.label]=r.createBuffer({label:this._label,size:n.data.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),this._device.queue.writeBuffer(this._uniformBuffers[n.label],0,n.data)})}setCSCode({csDefine:t,csMain:r}){this._csDefine=t,this._csMain=r,this._needsUpdatePipeline=!0}setSize(t,r){t=Math.ceil(t),r=Math.ceil(r);let e=t!==this._width||r!==this._height;this._width=t,this._height=r,e&&(this._needsResizeBuffer=!0,this._needsUpdatePipeline=!0)}setExecuteSize(t,r){t=Math.ceil(t),r=Math.ceil(r),this._execWidth=t,this._execHeight=r}setOutputParams(t){this.autoUpdateOutputBuffer&&this._updateOutputBuffers(t),this._needsUpdatePipeline=!0}setOutputBuffers(t){this._outputBuffers=Object.keys(t).reduce((r,e)=>(r[e]={buffer:t[e],params:{channels:4}},r),{})}setUniform(t,r){let e=this._uniformBuffers[t];this._device.queue.writeBuffer(e,0,r)}getOutput(t){return this._needsResizeBuffer&&this.autoUpdateOutputBuffer&&(this._resizeOutputBuffers(),this._needsResizeBuffer=!1),this._outputBuffers[t].buffer}dispose(t=!0){Object.keys(this._uniformBuffers).forEach(r=>{this._uniformBuffers[r].destroy()}),t&&Object.keys(this._outputBuffers).forEach(r=>{this._outputBuffers[r].buffer.destroy()})}_createBuffer(t){let r=this._width*this._height*4*4;return this._device.createBuffer({label:this._label,size:Math.max(r,80),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC})}_resizeOutputBuffers(){let t=this._outputBuffers;for(let r in t){let{buffer:e,params:n}=t[r];e.destroy(),t[r].buffer=this._createBuffer(n)}}_updateOutputBuffers(t){let r=this._outputBuffers;for(let e in t){let n=t[e];if(!nn(n,r[e]?.params||{})){r[e]?.buffer.destroy();let i=this._createBuffer(n);r[e]={buffer:i,params:n}}}}_updatePipeline(t,r){if(!this._needsUpdatePipeline)return;this._needsUpdatePipeline=!1;let e=this._device,n=this._getFullCs(t,r);n!==this._csCode&&(this._csCode=n,this._pipeline=e.createComputePipeline({label:this._label,layout:"auto",compute:{module:e.createShaderModule({label:this._label,code:n}),entryPoint:"main"}}),this._updateBindGroups())}_getFullCs(t,r){let e=this._inputs,n=this._uniforms,i=0,a=this._groupOffsets={inputs:0,uniforms:0,outputs:0};return e.length>0&&i++,n.length>0&&(a.uniforms=i,i++),a.outputs=i,`
${e.sort().map((s,l)=>{let p=`@group(${a.inputs}) @binding(${l}) `,c=`in_${s}`;return r[s]==="texture"?`${p} var ${c}: texture_2d<f32>;`:`${p} var<storage, read> ${c}: array<vec${t[s].channels}f>;`}).join(`
`)}
${this._uniforms.map((s,l)=>`@group(${a.uniforms}) @binding(${l}) var<uniform> ${s.label}: ${s.type};`).join(`
`)}

${this._outputs.map((s,l)=>`@group(${a.outputs}) @binding(${l}) var<storage, read_write> out_${s}: array<vec${this._outputBuffers[s].params.channels}f>;`).join(`
`)}
${this._csDefine??""}
@compute @workgroup_size(${se}, ${se}, 1)
fn main(@builtin(global_invocation_id) globalId: vec3u) {
${this._csMain}
}
`}_updateBindGroups(){let t=[],r=this._device,e=this._groupOffsets;this._uniforms.length>0&&(t[e.uniforms]=r.createBindGroup({label:this._label,layout:this._pipeline.getBindGroupLayout(e.uniforms),entries:this._uniforms.map((n,i)=>({binding:i,resource:{buffer:this._uniformBuffers[n.label]}}))})),this._bindGroups=t}createPass(t,r){this._needsResizeBuffer&&this.autoUpdateOutputBuffer&&(this._resizeOutputBuffers(),this._needsResizeBuffer=!1);let e=this._inputs.reduce((a,u)=>(a[u]=r[u].buffer?"buffer":"texture",a),{});this._updatePipeline(r,e);let n=this._groupOffsets;this._inputs.length>0&&(this._bindGroups[n.inputs]=this._device.createBindGroup({label:this._label,layout:this._pipeline.getBindGroupLayout(n.inputs),entries:this._inputs.map((a,u)=>({binding:u,resource:r[a].buffer?{buffer:r[a].buffer}:r[a].texture.createView()}))})),this._bindGroups[n.outputs]=this._device.createBindGroup({label:this._label,layout:this._pipeline.getBindGroupLayout(n.outputs),entries:this._outputs.map((a,u)=>({binding:u,resource:{buffer:this._outputBuffers[a].buffer}}))});let i=t.beginComputePass();i.setPipeline(this._pipeline),this._bindGroups.forEach((a,u)=>{i.setBindGroup(u,a)}),i.dispatchWorkgroups(Math.ceil((this._execWidth??this._width)/se),Math.ceil((this._execHeight??this._height)/se),1),i.end()}};var Rr=1412.83765,Lr=1.64593172,Ur=.431384981,Dr=-.00294139609,Fr=.192653254,Gr=.00626026094,Wr=.998620152,an=15794576e-13,sn=.0322087631,un=.00223151711,cn=.370974749,Xr=65504,Yr=Vr(Xr),ln=1/Yr,pn=Yr,qr=Math.log(Xr+1),dn=1/qr;function Vr(o){return o<=an?Rr*o:o<=sn?Lr*Math.pow(o,Ur)+Dr:Fr*Math.log(o+Gr)+Wr}function fn(o){return o<=un?o/Rr:o<=cn?Math.pow((o-Dr)/Lr,1/Ur):Math.exp((o-Wr)/Fr)-Gr}function hn(o,t){return t==="log"?Math.log(o+1)*dn:Vr(o)*ln}function mn(o,t){return t==="log"?Math.exp(o*qr)-1:fn(o*pn)}function He({data:o,channels:t,inputScale:r,transfer:e="pu"}){let n=new Float32Array(o);for(let i=0;i<n.length;i+=t)for(let a=0;a<3;a++)n[i+a]=hn(n[i+a]*r,e);return n}function je({data:o,channels:t,inputScale:r,transfer:e="pu"}){let n=new Float32Array(o),i=1/r;for(let a=0;a<n.length;a+=t)for(let u=0;u<3;u++)n[a+u]=mn(n[a+u],e)*i;return n}var jr=1412.83765,Kr=1.64593172,Zr=.431384981,Jr=-.00294139609,Qr=.192653254,to=.00626026094,eo=.998620152,ro=15794576e-13,oo=.0322087631,gn=.00223151711,bn=.370974749;function xn(o){return o<=ro?o=jr*o:o<=oo?o=Kr*Math.pow(o,Zr)+Jr:o=Qr*Math.log(o+to)+eo,o}var io=65504,no=xn(io),yn=1/no,wn=no,Ke=Math.log(io+1),vn=1/Ke,Pt=class{x;y;width;height;constructor(t,r,e,n){this.x=t,this.y=r,this.width=e,this.height=n}};function ao({data:o,channels:t}){let r=0;for(let a=0;a<o.length;a+=t){let u=o[a],s=o[a+1],l=o[a+2],p=.212671*u+.71516*s+.072169*l;r+=Math.log2(p+1e-4)}let e=o.length/t,n=r/e;return .18/Math.pow(2,n)}var Hr=`
const a = ${jr};
const b = ${Kr};
const c = ${Zr};
const d = ${Jr};
const e = ${Qr};
const f = ${to};
const g = ${eo};
const y0 =${ro};
const y1 =${oo};
const x0 =${gn};
const x1 =${bn};

const normScale = ${yn};
const rcpNormScale = ${wn};
`,ue=class{_device;_isHDR;_hdrTransfer;_inputPassAux;_inputPassColor;_outputPass;_copyPass;_isInputTexture;constructor(t,r,e="pu"){this._device=t,this._isHDR=r,this._hdrTransfer=e;let n=[{label:"inputScale",type:"f32",data:new Float32Array([1])},{label:"inputSize",type:"vec2i",data:new Int32Array(2)},{label:"outputSize",type:"vec2i",data:new Int32Array(2)},{label:"inputOffset",type:"vec2i",data:new Int32Array(2)}];this._inputPassAux=new yt("inputPassAux",this._device,{inputs:["color","albedo","normal"],outputs:["color","albedo","normal"],uniforms:n,csDefine:"",csMain:""}),this._inputPassColor=new yt("inputPassColor",this._device,{inputs:["color"],outputs:["color"],uniforms:n,csDefine:"",csMain:""}),this._outputPass=new yt("outputPass",this._device,{inputs:["color","raw"],outputs:["color"],uniforms:[{label:"inputScale",type:"f32",data:new Float32Array([1])},{label:"inputSize",type:"vec2i",data:new Int32Array(2)},{label:"outputSize",type:"vec2i",data:new Int32Array(2)},{label:"imageSize",type:"vec2i",data:new Int32Array(2)},{label:"inputOffset",type:"vec2i",data:new Int32Array(2)},{label:"outputOffset",type:"vec2i",data:new Int32Array(2)}],csDefine:"",csMain:""}),this._copyPass=new yt("copyPass",this._device,{inputs:["color"],outputs:["color"],autoUpdateOutputBuffer:!1,uniforms:[{label:"size",type:"vec2i",data:new Int32Array(2)}],csMain:`
let outIdx = i32(globalId.x + globalId.y * u32(size.x));
out_color[outIdx] = textureLoad(in_color, globalId.xy, 0);
`}),this._inputPassAux.setOutputParams({color:{channels:3},albedo:{channels:3},normal:{channels:3}}),this._inputPassColor.setOutputParams({color:{channels:3}}),this._outputPass.setOutputParams({color:{channels:4}})}_updatePasses(t,r=!1){if(this._isInputTexture!=null&&this._isInputTexture===t)return;this._isInputTexture=t;let e=this._isHDR,n=this._hdrTransfer==="log"?"fn HDRForward(y: f32) -> f32 { return log(y + 1.0) * logNormScale; }":`fn HDRForward(y: f32) -> f32 {
  if (y <= y0) { return a * y * normScale; }
  else if (y <= y1) { return (b * pow(y, c) + d) * normScale; }
  else { return (e * log(y + f) + g) * normScale; }
}`,i=this._hdrTransfer==="log"?"fn HDRInverse(x: f32) -> f32 { return exp(x * logXMax) - 1.0; }":`fn HDRInverse(x: f32) -> f32 {
  let y = x * rcpNormScale;
  if (y <= x0) { return y / a; }
  else if (y <= x1) { return pow((y - d) / b, 1 / c); }
  else { return exp((y - g) / e) - f; }
}`,a=`
${Hr}
const logXMax = ${Ke};
const logNormScale = ${vn};
${n}`;function u(l){return t?`textureLoad(in_${l}, vec2u(inputPosition), 0)`:`in_${l}[inIdx]`}let s=`
let x = i32(globalId.x);
let y = i32(globalId.y);
let inputPosition = clamp(
  vec2i(x, y) + inputOffset,
  vec2i(0),
  inputSize - vec2i(1)
);
let inIdx = inputPosition.y * inputSize.x + inputPosition.x;
let col = ${u("color")};

let outIdx = y * outputSize.x + x;

if (${r}) {
  // Denoise the inversed alpha. Or the anti aliased edge will be too dark after denoised
  out_color[outIdx] = vec3f(1.0 - col.a);
}
else if (${e}) {
  out_color[outIdx] = vec3f(HDRForward(col.r * inputScale), HDRForward(col.g * inputScale), HDRForward(col.b * inputScale));
}
else {
  out_color[outIdx] = col.rgb;
}
`;this._inputPassAux.setCSCode({csDefine:a,csMain:`
${s}
let alb = ${u("albedo")};
let nor = ${u("normal")};
out_normal[outIdx] = nor.rgb;
out_albedo[outIdx] = alb.rgb;
  `}),this._inputPassColor.setCSCode({csDefine:a,csMain:`
${s}
`}),this._outputPass.setCSCode({csDefine:`
${Hr}
const logXMax = ${Ke};
${i}
`,csMain:`
let x = i32(globalId.x);
let y = i32(globalId.y);
if (x >= outputSize.x || y >= outputSize.y) {
  return;
}
let inIdx = (y + inputOffset.y) * inputSize.x + x + inputOffset.x;
let outIdx = (y + outputOffset.y) * imageSize.x + x + outputOffset.x;
let col = in_color[inIdx];
let raw = ${t?"textureLoad(in_raw, globalId.xy + vec2u(outputOffset), 0)":"in_raw[outIdx]"};

if (${r}) {
  out_color[outIdx] = vec4f(raw.rgb, 1.0 - col.r);
}
else if (${e}) {
  out_color[outIdx] = vec4f(
    vec3f(HDRInverse(col.r), HDRInverse(col.g), HDRInverse(col.b)) / inputScale,
    // Pick the alpha
    raw.a
  );
}
else {
  out_color[outIdx] = vec4f(col.rgb, raw.a);
}
`})}setImageSize(t,r){this._inputPassAux.setUniform("inputSize",new Int32Array([t,r])),this._inputPassColor.setUniform("inputSize",new Int32Array([t,r])),this._outputPass.setUniform("imageSize",new Int32Array([t,r])),this._outputPass.setSize(t,r),this._copyPass.setSize(t,r),this._copyPass.setUniform("size",new Int32Array([t,r]))}setInputTile(t){let r=new Int32Array([t.width,t.height]);[this._inputPassAux,this._inputPassColor].forEach(e=>{e.setUniform("inputOffset",new Int32Array([t.x,t.y])),e.setUniform("outputSize",r),e.setSize(r[0],r[1])}),this._outputPass.setUniform("inputSize",r)}setOutputTile(t,r){let e=this._outputPass,n=new Int32Array([t.width,t.height]),i=t.x-r.x,a=t.y-r.y;e.setUniform("outputSize",n),e.setUniform("inputOffset",new Int32Array([i,a])),e.setUniform("outputOffset",new Int32Array([t.x,t.y])),e.setExecuteSize(n[0],n[1])}forward(t,r,e,n){let i=t instanceof GPUTexture;this._updatePasses(i,n);let a=this._inputPassAux,u=this._inputPassColor,s=this._device.createCommandEncoder();function l(p){return p instanceof GPUTexture?{texture:p,channels:4}:{buffer:p,channels:4}}return r&&e?a.createPass(s,{color:l(t),albedo:l(r),normal:l(e)}):u.createPass(s,{color:l(t)}),this._device.queue.submit([s.finish()]),r&&e?{color:a.getOutput("color"),albedo:a.getOutput("albedo"),normal:a.getOutput("normal")}:{color:u.getOutput("color")}}inverse(t,r){let n=this._device.createCommandEncoder(),i=this._outputPass;return i.createPass(n,{color:{buffer:t,channels:4},raw:r instanceof GPUBuffer?{buffer:r,channels:4}:{texture:r,channels:4}}),this._device.queue.submit([n.finish()]),i.getOutput("color")}copyInputDataToOutput(t){let r=this._device.createCommandEncoder(),n=this._outputPass.getOutput("color"),i=this._copyPass;t instanceof GPUTexture?(i.setOutputBuffers({color:n}),i.createPass(r,{color:{texture:t,channels:4}})):r.copyBufferToBuffer(t,0,n,0,n.size),this._device.queue.submit([r.finish()])}dispose(){this._outputPass.dispose(),this._inputPassAux.dispose(),this._inputPassColor.dispose(),this._copyPass.dispose(!1)}};function St(o,t){return Math.ceil(o/t)*t}function uo(o,t){return Math.floor(o/t)*t}function so(o,t,r){let e=Math.round(r*o/t),n=Math.round((r+1)*o/t);return{start:e,end:n}}function ce(o,t,r,e=0){let n=t-o,i=Math.max(e,St(n,16)),a=o-Math.floor((i-n)/2);return a=le(a,0,Math.max(0,r-i)),{start:a,end:a+i}}function de(o,t,r,e){if(!Number.isInteger(o)||o<=0||!Number.isInteger(t)||t<=0)throw new Error("Tile grid dimensions must be positive integers");if(!Number.isFinite(r)||r<=0)throw new Error("Maximum tile size must be positive");if(!Number.isFinite(e)||e<0)throw new Error("Tile overlap must be non-negative");let n=Math.max(16,uo(r,16)),i=St(e,16),a=Math.max(1,Math.ceil(o/n)),u=Math.max(1,Math.ceil(t/n)),s=[],l=0,p=0;for(let h=0;h<u;h++){let m=so(t,u,h);for(let x=0;x<a;x++){let b=so(o,a,x),g={start:x===0?b.start:Math.max(0,b.start-i),end:x===a-1?b.end:Math.min(o,b.end+i)},y={start:h===0?m.start:Math.max(0,m.start-i),end:h===u-1?m.end:Math.min(t,m.end+i)},E=ce(g.start,g.end,o),v=ce(y.start,y.end,t),P={x:b.start,y:m.start,width:b.end-b.start,height:m.end-m.start},I={x:E.start,y:v.start,width:E.end-E.start,height:v.end-v.start};l=Math.max(l,P.width),p=Math.max(p,P.height),s.push({column:x,row:h,input:I,output:P})}}let c=()=>new Set(s.map(({input:h})=>`${h.width}x${h.height}`));if(c().size>2){let h=Math.max(...s.map(({input:g})=>g.width)),m=Math.max(...s.map(({input:g})=>g.height)),x=s.reduce((g,{input:y})=>g+h*y.height,0),b=s.reduce((g,{input:y})=>g+y.width*m,0);if(x<=b)for(let g of s){let y=ce(g.input.x,g.input.x+g.input.width,o,h);g.input.x=y.start,g.input.width=y.end-y.start}else for(let g of s){let y=ce(g.input.y,g.input.y+g.input.height,t,m);g.input.y=y.start,g.input.height=y.end-y.start}}let d=c(),f=s.reduce((h,{input:m})=>h+m.width*m.height,0);return{columns:a,rows:u,overlap:i,maxOutputWidth:l,maxOutputHeight:p,inputPixelCount:f,inputShapeCount:d.size,tiles:s}}function le(o,t,r){return Math.min(Math.max(o,t),r)}function _n(o,t){let r=[...o].sort((e,n)=>e-n);return r[Math.ceil(r.length*t)-1]}var pe=class{enabled;maxTileSize;minTileSize;targetTileTimeMs;_tileSize;_adjustmentStep;_smoothedTileTimeMs;_completeExecutionsSinceChange=0;constructor(t,r=!0){let e=typeof r=="object"?r:{};this.enabled=r!==!1,this.maxTileSize=Math.max(16,uo(t,16)),this.minTileSize=le(St(e.minTileSize??256,16),16,this.maxTileSize),this.targetTileTimeMs=Math.max(1,e.targetTileTimeMs??16),this._adjustmentStep=Math.max(16,St(e.adjustmentStep??16,16)),this._tileSize=this.enabled?le(St(e.initialTileSize??432,16),this.minTileSize,this.maxTileSize):this.maxTileSize}get tileSize(){return this._tileSize}observe(t){if(!this.enabled||t.length===0)return!1;let r=t.filter(a=>Number.isFinite(a)&&a>=0);if(r.length===0)return!1;let e=r.length>=3?r.slice(1):r,n=_n(e,.75);if(this._smoothedTileTimeMs=this._smoothedTileTimeMs===void 0?n:this._smoothedTileTimeMs*.65+n*.35,this._completeExecutionsSinceChange++,this._completeExecutionsSinceChange<2)return!1;let i=this._tileSize;return this._smoothedTileTimeMs>this.targetTileTimeMs*1.25?i-=this._adjustmentStep:this._smoothedTileTimeMs<this.targetTileTimeMs*.65&&(i+=this._adjustmentStep),i=le(St(i,16),this.minTileSize,this.maxTileSize),i===this._tileSize?!1:(this._tileSize=i,this._smoothedTileTimeMs=void 0,this._completeExecutionsSinceChange=0,!0)}};function A(o,t){return{op:"conv2d",id:o,input:t,weight:`${o}.weight`,bias:`${o}.bias`,activation:"relu",padding:"same"}}function dt(o,t){return{op:"maxPool2d",id:o,input:t,size:2,stride:2,padding:"same"}}function ft(o,t){return{op:"upsample2d",id:o,input:t,scale:2,mode:"nearest"}}function ht(o,t,r){return{op:"concat",id:o,inputs:[t,r],axis:"channels"}}var po={schemaVersion:1,id:"oidn-unet-small-v1",family:"oidn-unet-small",input:"input",output:"dec_conv0",receptiveField:174,nodes:[A("enc_conv0","input"),A("enc_conv1","enc_conv0"),dt("pool1","enc_conv1"),A("enc_conv2","pool1"),dt("pool2","enc_conv2"),A("enc_conv3","pool2"),dt("pool3","enc_conv3"),A("enc_conv4","pool3"),dt("pool4","enc_conv4"),A("enc_conv5a","pool4"),A("enc_conv5b","enc_conv5a"),ft("up4","enc_conv5b"),ht("concat4","up4","pool3"),A("dec_conv4a","concat4"),A("dec_conv4b","dec_conv4a"),ft("up3","dec_conv4b"),ht("concat3","up3","pool2"),A("dec_conv3a","concat3"),A("dec_conv3b","dec_conv3a"),ft("up2","dec_conv3b"),ht("concat2","up2","pool1"),A("dec_conv2a","concat2"),A("dec_conv2b","dec_conv2a"),ft("up1","dec_conv2b"),ht("concat1","up1","input"),A("dec_conv1a","concat1"),A("dec_conv1b","dec_conv1a"),A("dec_conv0","dec_conv1b")]},fo={schemaVersion:1,id:"oidn-unet-large-v1",family:"oidn-unet-large",input:"input",output:"dec_conv1c",receptiveField:202,nodes:[A("enc_conv1a","input"),A("enc_conv1b","enc_conv1a"),dt("pool1","enc_conv1b"),A("enc_conv2a","pool1"),A("enc_conv2b","enc_conv2a"),dt("pool2","enc_conv2b"),A("enc_conv3a","pool2"),A("enc_conv3b","enc_conv3a"),dt("pool3","enc_conv3b"),A("enc_conv4a","pool3"),A("enc_conv4b","enc_conv4a"),dt("pool4","enc_conv4b"),A("enc_conv5a","pool4"),A("enc_conv5b","enc_conv5a"),ft("up4","enc_conv5b"),ht("concat4","up4","pool3"),A("dec_conv4a","concat4"),A("dec_conv4b","dec_conv4a"),ft("up3","dec_conv4b"),ht("concat3","up3","pool2"),A("dec_conv3a","concat3"),A("dec_conv3b","dec_conv3a"),ft("up2","dec_conv3b"),ht("concat2","up2","pool1"),A("dec_conv2a","concat2"),A("dec_conv2b","dec_conv2a"),ft("up1","dec_conv2b"),ht("concat1","up1","input"),A("dec_conv1a","concat1"),A("dec_conv1b","dec_conv1a"),A("dec_conv1c","dec_conv1b")]},kn=[po,fo];function ho(o){let t=new Set;for(let r of o.nodes)r.op==="conv2d"&&(t.add(r.weight),t.add(r.bias));return t}function co(o){return o.desc.getByteSize()}function mo(o){return[...o].sort().join(", ")}function fe(o,t=kn){let r=t.filter(e=>{let n=ho(e);return[...n].some(i=>!o.has(i))?!1:e.allowAdditionalTensors===!0||[...o.keys()].every(i=>n.has(i))});if(r.length===1)return r[0];throw r.length>1?new Error(`Ambiguous OIDN model topology: ${r.map(e=>e.id).join(", ")}`):new Error(`Unsupported OIDN model topology. TZA tensors: ${mo(o.keys())}`)}function lo(o,t,r){let e=o.get(t);if(!e)throw new Error(`Model ${r} is missing tensor ${t}`);if(e.data.byteLength!==co(e))throw new Error(`Tensor ${t} has ${e.data.byteLength} bytes, expected ${co(e)}`);return e}function Ze(o,t=fe(o)){if(t.schemaVersion!==1)throw new Error(`Unsupported model descriptor schema ${t.schemaVersion}`);let r=ho(t);if(!t.allowAdditionalTensors){let c=[...o.keys()].filter(d=>!r.has(d));if(c.length>0)throw new Error(`Model ${t.id} has unexpected tensors: ${mo(c)}`)}let e=new Map,n=new Map,i=new Map,a=new Set([t.input]),u,s,l=(c,d)=>{let f=e.get(c);if(f===void 0)throw new Error(`Model ${t.id} node ${d} reads unknown or forward value ${c}`);return f};for(let c of t.nodes){if(a.has(c.id))throw new Error(`Model ${t.id} produces duplicate value ${c.id}`);if(c.op==="conv2d"){let d=lo(o,c.weight,t.id),f=lo(o,c.bias,t.id),h=d.desc.dims;if(d.desc.layout!=="oihw"||h.length!==4)throw new Error(`Tensor ${c.weight} must use OIHW layout`);if(h[2]!==3||h[3]!==3)throw new Error(`Tensor ${c.weight} must use a 3x3 kernel`);if(f.desc.layout!=="x"||f.desc.dims.length!==1)throw new Error(`Tensor ${c.bias} must be a one-dimensional bias`);if(f.desc.dims[0]!==h[0])throw new Error(`Tensor ${c.bias} has ${f.desc.dims[0]} channels, expected ${h[0]}`);if(d.desc.dataType!==f.desc.dataType)throw new Error(`Weight and bias dtype differ for ${c.id}`);if(s&&s!==d.desc.dataType)throw new Error(`Mixed tensor dtypes are not supported by model ${t.id}`);s=d.desc.dataType,c.input===t.input&&u===void 0&&(u=h[1],e.set(t.input,u));let m=l(c.input,c.id);if(m!==h[1])throw new Error(`Tensor ${c.weight} expects ${h[1]} input channels, but ${c.input} provides ${m}`);e.set(c.id,h[0]),n.set(c.id,{weight:d,bias:f,inputChannels:h[1],outputChannels:h[0],kernelHeight:h[2],kernelWidth:h[3]}),i.set(c.id,{inputChannels:h[1],outputChannels:h[0]})}else if(c.op==="concat"){if(c.inputs.length<2)throw new Error(`Concat ${c.id} requires at least two inputs`);let d=c.inputs.reduce((f,h)=>f+l(h,c.id),0);e.set(c.id,d)}else e.set(c.id,l(c.input,c.id));a.add(c.id)}if(u===void 0||s===void 0)throw new Error(`Model ${t.id} has no convolution reading its input`);let p=e.get(t.output);if(p===void 0)throw new Error(`Model ${t.id} output ${t.output} is not produced`);if(p!==3)throw new Error(`Model ${t.id} must produce 3 channels, got ${p}`);return{spec:t,inputChannels:u,outputChannels:p,tensorDataType:s,channelsByValue:e,convChannels:i,convTensors:n}}var go="This is not an object",bo="This is not a Float16Array object",Je="This constructor is not a subclass of Float16Array",he="The constructor property value is not an object",xo="Species constructor didn't return TypedArray object",yo="Derived constructor created TypedArray object which was too small length",Bt="Attempting to access detached ArrayBuffer",Yt="Cannot convert undefined or null to object",me="Cannot mix BigInt and other types, use explicit conversions",Qe="@@iterator property is not callable",tr="Reduce of empty array with no initial value",wo="The comparison function must be either a function or undefined",ge="Offset is out of bounds";function N(o){return(t,...r)=>q(o,t,r)}function Mt(o,t){return N(mt(o,t).get)}var{apply:q,construct:Ct,defineProperty:rr,get:xe,getOwnPropertyDescriptor:mt,getPrototypeOf:Nt,has:qt,ownKeys:ye,set:or,setPrototypeOf:ir}=Reflect,vo=Proxy,{EPSILON:_o,MAX_SAFE_INTEGER:nr,isFinite:we,isNaN:lt}=Number,{iterator:Z,species:ko,toStringTag:ve,for:To}=Symbol,wt=Object,{create:Vt,defineProperty:vt,freeze:Eo,is:ar}=wt,er=wt.prototype,Io=er.__lookupGetter__?N(er.__lookupGetter__):(o,t)=>{if(o==null)throw O(Yt);let r=wt(o);do{let e=mt(r,t);if(e!==void 0)return it(e,"get")?e.get:void 0}while((r=Nt(r))!==null)},it=wt.hasOwn||N(er.hasOwnProperty),Ao=Array,sr=Ao.isArray,_e=Ao.prototype,$o=N(_e.join),Po=N(_e.push),So=N(_e.toLocaleString),Ht=_e[Z],Bo=N(Ht),{abs:Mo,trunc:ke}=Math,Ot=ArrayBuffer,Co=Ot.isView,No=Ot.prototype,Oo=N(No.slice),zo=Mt(No,"byteLength"),be=typeof SharedArrayBuffer<"u"?SharedArrayBuffer:null,Ro=be&&Mt(be.prototype,"byteLength"),Te=Nt(Uint8Array),Tn=Te.from,D=Te.prototype,Lo=D[Z],Uo=N(D.keys),Do=N(D.values),Fo=N(D.entries),Go=N(D.set),ur=N(D.reverse),Wo=N(D.fill),Xo=N(D.copyWithin),cr=N(D.sort),zt=N(D.slice),Yo=N(D.subarray),F=Mt(D,"buffer"),gt=Mt(D,"byteOffset"),S=Mt(D,"length"),lr=Mt(D,ve),qo=Uint8Array,V=Uint16Array,pr=(...o)=>q(Tn,V,o),Ee=Uint32Array,Vo=Float32Array,pt=Nt([][Z]()),Rt=N(pt.next),Ho=N((function*(){})().next),jo=Nt(pt),Ko=DataView.prototype,Sa=N(Ko.getUint16),Ba=N(Ko.setUint16),O=TypeError,Ie=RangeError,dr=WeakSet,Zo=dr.prototype,Jo=N(Zo.add),Qo=N(Zo.has),Lt=WeakMap,fr=Lt.prototype,Ut=N(fr.get),ti=N(fr.has),jt=N(fr.set);var ei=new Lt,En=Vt(null,{next:{value:function(){let t=Ut(ei,this);return Rt(t)}},[Z]:{value:function(){return this}}});function Kt(o){if(o[Z]===Ht&&pt.next===Rt)return o;let t=Vt(En);return jt(ei,t,Bo(o)),t}var ri=new Lt,oi=Vt(jo,{next:{value:function(){let t=Ut(ri,this);return Ho(t)},writable:!0,configurable:!0}});for(let o of ye(pt))o!=="next"&&vt(oi,o,mt(pt,o));function hr(o){let t=Vt(oi);return jt(ri,t,o),t}function _t(o){return o!==null&&typeof o=="object"||typeof o=="function"}function mr(o){return o!==null&&typeof o=="object"}function Zt(o){return lr(o)!==void 0}function Ae(o){let t=lr(o);return t==="BigInt64Array"||t==="BigUint64Array"}function In(o){try{return sr(o)?!1:(zo(o),!0)}catch{return!1}}function gr(o){if(be===null)return!1;try{return Ro(o),!0}catch{return!1}}function ii(o){return In(o)||gr(o)}function br(o){return sr(o)?o[Z]===Ht&&pt.next===Rt:!1}function ni(o){return Zt(o)?o[Z]===Lo&&pt.next===Rt:!1}function Jt(o){if(typeof o!="string")return!1;let t=+o;return o!==t+""||!we(t)?!1:t===ke(t)}var Qt=To("__Float16Array__");function ai(o){if(!mr(o))return!1;let t=Nt(o);if(!mr(t))return!1;let r=t.constructor;if(r===void 0)return!1;if(!_t(r))throw O(he);return qt(r,Qt)}var xr=1/_o;function An(o){return o+xr-xr}var ui=6103515625e-14,$n=65504,ci=.0009765625,si=ci*ui,Pn=ci*xr;function Sn(o){let t=+o;if(!we(t)||t===0)return t;let r=t>0?1:-1,e=Mo(t);if(e<ui)return r*An(e/si)*si;let n=(1+Pn)*e,i=n-(n-e);return i>$n||lt(i)?r*(1/0):r*i}var li=new Ot(4),pi=new Vo(li),di=new Ee(li),tt=new V(512),et=new qo(512);for(let o=0;o<256;++o){let t=o-127;t<-24?(tt[o]=0,tt[o|256]=32768,et[o]=24,et[o|256]=24):t<-14?(tt[o]=1024>>-t-14,tt[o|256]=1024>>-t-14|32768,et[o]=-t-1,et[o|256]=-t-1):t<=15?(tt[o]=t+15<<10,tt[o|256]=t+15<<10|32768,et[o]=13,et[o|256]=13):t<128?(tt[o]=31744,tt[o|256]=64512,et[o]=24,et[o|256]=24):(tt[o]=31744,tt[o|256]=64512,et[o]=13,et[o|256]=13)}function rt(o){pi[0]=Sn(o);let t=di[0],r=t>>23&511;return tt[r]+((t&8388607)>>et[r])}var yr=new Ee(2048);for(let o=1;o<1024;++o){let t=o<<13,r=0;for(;(t&8388608)===0;)t<<=1,r-=8388608;t&=-8388609,r+=947912704,yr[o]=t|r}for(let o=1024;o<2048;++o)yr[o]=939524096+(o-1024<<13);var Dt=new Ee(64);for(let o=1;o<31;++o)Dt[o]=o<<23;Dt[31]=1199570944;Dt[32]=2147483648;for(let o=33;o<63;++o)Dt[o]=2147483648+(o-32<<23);Dt[63]=3347054592;var fi=new V(64);for(let o=1;o<64;++o)o!==32&&(fi[o]=1024);function M(o){let t=o>>10;return di[0]=yr[fi[t]+(o&1023)]+Dt[t],pi[0]}function nt(o){let t=+o;return lt(t)||t===0?0:ke(t)}function $e(o){let t=nt(o);return t<0?0:t<nr?t:nr}function te(o,t){if(!_t(o))throw O(go);let r=o.constructor;if(r===void 0)return t;if(!_t(r))throw O(he);let e=r[ko];return e??t}function Ft(o){if(gr(o))return!1;try{return Oo(o,0,0),!1}catch{}return!0}function wr(o,t){let r=lt(o),e=lt(t);if(r&&e)return 0;if(r)return 1;if(e||o<t)return-1;if(o>t)return 1;if(o===0&&t===0){let n=ar(o,0),i=ar(t,0);if(!n&&i)return-1;if(n&&!i)return 1}return 0}var vr=2,Se=new Lt;function kt(o){return ti(Se,o)||!Co(o)&&ai(o)}function B(o){if(!kt(o))throw O(bo)}function Pe(o,t){let r=kt(o),e=Zt(o);if(!r&&!e)throw O(xo);if(typeof t=="number"){let n;if(r){let i=T(o);n=S(i)}else n=S(o);if(n<t)throw O(yo)}if(Ae(o))throw O(me)}function T(o){let t=Ut(Se,o);if(t!==void 0){let n=F(t);if(Ft(n))throw O(Bt);return t}let r=o.buffer;if(Ft(r))throw O(Bt);let e=Ct(H,[r,o.byteOffset,o.length],o.constructor);return Ut(Se,e)}function hi(o){let t=S(o),r=[];for(let e=0;e<t;++e)r[e]=M(o[e]);return r}var mi=new dr;for(let o of ye(D)){if(o===ve)continue;let t=mt(D,o);it(t,"get")&&typeof t.get=="function"&&Jo(mi,t.get)}var Bn=Eo({get(o,t,r){return Jt(t)&&it(o,t)?M(xe(o,t)):Qo(mi,Io(o,t))?xe(o,t):xe(o,t,r)},set(o,t,r,e){return Jt(t)&&it(o,t)?or(o,t,rt(r)):or(o,t,r,e)},getOwnPropertyDescriptor(o,t){if(Jt(t)&&it(o,t)){let r=mt(o,t);return r.value=M(r.value),r}return mt(o,t)},defineProperty(o,t,r){return Jt(t)&&it(o,t)&&it(r,"value")?(r.value=rt(r.value),rr(o,t,r)):rr(o,t,r)}}),H=class o{constructor(t,r,e){let n;if(kt(t))n=Ct(V,[T(t)],new.target);else if(_t(t)&&!ii(t)){let a,u;if(Zt(t)){a=t,u=S(t);let s=F(t);if(Ft(s))throw O(Bt);if(Ae(t))throw O(me);let l=new Ot(u*vr);n=Ct(V,[l],new.target)}else{let s=t[Z];if(s!=null&&typeof s!="function")throw O(Qe);s!=null?br(t)?(a=t,u=t.length):(a=[...t],u=a.length):(a=t,u=$e(a.length)),n=Ct(V,[u],new.target)}for(let s=0;s<u;++s)n[s]=rt(a[s])}else n=Ct(V,arguments,new.target);let i=new vo(n,Bn);return jt(Se,i,n),i}static from(t,...r){let e=this;if(!qt(e,Qt))throw O(Je);if(e===o){if(kt(t)&&r.length===0){let p=T(t),c=new V(F(p),gt(p),S(p));return new o(F(zt(c)))}if(r.length===0)return new o(F(pr(t,rt)));let s=r[0],l=r[1];return new o(F(pr(t,function(p,...c){return rt(q(s,this,[p,...Kt(c)]))},l)))}let n,i,a=t[Z];if(a!=null&&typeof a!="function")throw O(Qe);if(a!=null)br(t)?(n=t,i=t.length):ni(t)?(n=t,i=S(t)):(n=[...t],i=n.length);else{if(t==null)throw O(Yt);n=wt(t),i=$e(n.length)}let u=new e(i);if(r.length===0)for(let s=0;s<i;++s)u[s]=n[s];else{let s=r[0],l=r[1];for(let p=0;p<i;++p)u[p]=q(s,l,[n[p],p])}return u}static of(...t){let r=this;if(!qt(r,Qt))throw O(Je);let e=t.length;if(r===o){let i=new o(e),a=T(i);for(let u=0;u<e;++u)a[u]=rt(t[u]);return i}let n=new r(e);for(let i=0;i<e;++i)n[i]=t[i];return n}keys(){B(this);let t=T(this);return Uo(t)}values(){B(this);let t=T(this);return hr((function*(){for(let r of Do(t))yield M(r)})())}entries(){B(this);let t=T(this);return hr((function*(){for(let[r,e]of Fo(t))yield[r,M(e)]})())}at(t){B(this);let r=T(this),e=S(r),n=nt(t),i=n>=0?n:e+n;if(!(i<0||i>=e))return M(r[i])}with(t,r){B(this);let e=T(this),n=S(e),i=nt(t),a=i>=0?i:n+i,u=+r;if(a<0||a>=n)throw Ie(ge);let s=new V(F(e),gt(e),S(e)),l=new o(F(zt(s))),p=T(l);return p[a]=rt(u),l}map(t,...r){B(this);let e=T(this),n=S(e),i=r[0],a=te(e,o);if(a===o){let s=new o(n),l=T(s);for(let p=0;p<n;++p){let c=M(e[p]);l[p]=rt(q(t,i,[c,p,this]))}return s}let u=new a(n);Pe(u,n);for(let s=0;s<n;++s){let l=M(e[s]);u[s]=q(t,i,[l,s,this])}return u}filter(t,...r){B(this);let e=T(this),n=S(e),i=r[0],a=[];for(let l=0;l<n;++l){let p=M(e[l]);q(t,i,[p,l,this])&&Po(a,p)}let u=te(e,o),s=new u(a);return Pe(s),s}reduce(t,...r){B(this);let e=T(this),n=S(e);if(n===0&&r.length===0)throw O(tr);let i,a;r.length===0?(i=M(e[0]),a=1):(i=r[0],a=0);for(let u=a;u<n;++u)i=t(i,M(e[u]),u,this);return i}reduceRight(t,...r){B(this);let e=T(this),n=S(e);if(n===0&&r.length===0)throw O(tr);let i,a;r.length===0?(i=M(e[n-1]),a=n-2):(i=r[0],a=n-1);for(let u=a;u>=0;--u)i=t(i,M(e[u]),u,this);return i}forEach(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=0;a<n;++a)q(t,i,[M(e[a]),a,this])}find(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=0;a<n;++a){let u=M(e[a]);if(q(t,i,[u,a,this]))return u}}findIndex(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=0;a<n;++a){let u=M(e[a]);if(q(t,i,[u,a,this]))return a}return-1}findLast(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=n-1;a>=0;--a){let u=M(e[a]);if(q(t,i,[u,a,this]))return u}}findLastIndex(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=n-1;a>=0;--a){let u=M(e[a]);if(q(t,i,[u,a,this]))return a}return-1}every(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=0;a<n;++a)if(!q(t,i,[M(e[a]),a,this]))return!1;return!0}some(t,...r){B(this);let e=T(this),n=S(e),i=r[0];for(let a=0;a<n;++a)if(q(t,i,[M(e[a]),a,this]))return!0;return!1}set(t,...r){B(this);let e=T(this),n=nt(r[0]);if(n<0)throw Ie(ge);if(t==null)throw O(Yt);if(Ae(t))throw O(me);if(kt(t))return Go(T(this),T(t),n);if(Zt(t)){let s=F(t);if(Ft(s))throw O(Bt)}let i=S(e),a=wt(t),u=$e(a.length);if(n===1/0||u+n>i)throw Ie(ge);for(let s=0;s<u;++s)e[s+n]=rt(a[s])}reverse(){B(this);let t=T(this);return ur(t),this}toReversed(){B(this);let t=T(this),r=new V(F(t),gt(t),S(t)),e=new o(F(zt(r))),n=T(e);return ur(n),e}fill(t,...r){B(this);let e=T(this);return Wo(e,rt(t),...Kt(r)),this}copyWithin(t,r,...e){B(this);let n=T(this);return Xo(n,t,r,...Kt(e)),this}sort(t){B(this);let r=T(this),e=t!==void 0?t:wr;return cr(r,(n,i)=>e(M(n),M(i))),this}toSorted(t){B(this);let r=T(this);if(t!==void 0&&typeof t!="function")throw new O(wo);let e=t!==void 0?t:wr,n=new V(F(r),gt(r),S(r)),i=new o(F(zt(n))),a=T(i);return cr(a,(u,s)=>e(M(u),M(s))),i}slice(t,r){B(this);let e=T(this),n=te(e,o);if(n===o){let h=new V(F(e),gt(e),S(e));return new o(F(zt(h,t,r)))}let i=S(e),a=nt(t),u=r===void 0?i:nt(r),s;a===-1/0?s=0:a<0?s=i+a>0?i+a:0:s=i<a?i:a;let l;u===-1/0?l=0:u<0?l=i+u>0?i+u:0:l=i<u?i:u;let p=l-s>0?l-s:0,c=new n(p);if(Pe(c,p),p===0)return c;let d=F(e);if(Ft(d))throw O(Bt);let f=0;for(;s<l;)c[f]=M(e[s]),++s,++f;return c}subarray(t,r){B(this);let e=T(this),n=te(e,o),i=new V(F(e),gt(e),S(e)),a=Yo(i,t,r),u=new n(F(a),gt(a),S(a));return Pe(u),u}indexOf(t,...r){B(this);let e=T(this),n=S(e),i=nt(r[0]);if(i===1/0)return-1;i<0&&(i+=n,i<0&&(i=0));for(let a=i;a<n;++a)if(it(e,a)&&M(e[a])===t)return a;return-1}lastIndexOf(t,...r){B(this);let e=T(this),n=S(e),i=r.length>=1?nt(r[0]):n-1;if(i===-1/0)return-1;i>=0?i=i<n-1?i:n-1:i+=n;for(let a=i;a>=0;--a)if(it(e,a)&&M(e[a])===t)return a;return-1}includes(t,...r){B(this);let e=T(this),n=S(e),i=nt(r[0]);if(i===1/0)return!1;i<0&&(i+=n,i<0&&(i=0));let a=lt(t);for(let u=i;u<n;++u){let s=M(e[u]);if(a&&lt(s)||s===t)return!0}return!1}join(t){B(this);let r=T(this),e=hi(r);return $o(e,t)}toLocaleString(...t){B(this);let r=T(this),e=hi(r);return So(e,...Kt(t))}get[ve](){if(kt(this))return"Float16Array"}};vt(H,"BYTES_PER_ELEMENT",{value:vr});vt(H,Qt,{});ir(H,Te);var Be=H.prototype;vt(Be,"BYTES_PER_ELEMENT",{value:vr});vt(Be,Z,{value:Be.values,writable:!0,configurable:!0});ir(Be,D);function _r(o,t,r=!1){let e=o==="fp16"?2:4,n=100*t,i=r?9*t*4:0;return(n+i)*4*e}function Mn(o){return o==="fp16"?"vec4<f16>":"vec4<f32>"}function Cn(o){return o==="fp16"?`enable f16;
`:""}function Nn(o,t,r){let e=n=>`${r}[weightBase + ${n}u]`;return o==="fp16"?`
        let inputValue = vec4<f16>(${t});
        var partial = vec4<f16>(0.0h);
        partial = fma(${e(0)}, vec4<f16>(inputValue.x), partial);
        partial = fma(${e(1)}, vec4<f16>(inputValue.y), partial);
        partial = fma(${e(2)}, vec4<f16>(inputValue.z), partial);
        partial = fma(${e(3)}, vec4<f16>(inputValue.w), partial);
        acc += vec4<f32>(partial);
`:`
        let inputValue = vec4<f32>(${t});
        acc = fma(vec4<f32>(${e(0)}), vec4<f32>(inputValue.x), acc);
        acc = fma(vec4<f32>(${e(1)}), vec4<f32>(inputValue.y), acc);
        acc = fma(vec4<f32>(${e(2)}), vec4<f32>(inputValue.z), acc);
        acc = fma(vec4<f32>(${e(3)}), vec4<f32>(inputValue.w), acc);
`}function gi(o,t,r,e=!1){if(!Number.isInteger(r)||r<1)throw new Error(`Final RGB shader requires positive input blocks, got ${r}`);let n=Mn(o),i="vec4<f32>",a=100*r,u=9*r*4,s=t==="relu"?"max(acc, vec4<f32>(0.0))":"acc",l=Nn(o,"inputTile[patchBase + inputBlock]",e?"weightTile":"weights");return`${Cn(o)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}

@group(0) @binding(0) var<storage, read> inputData: array<${n}>;
@group(0) @binding(1) var<storage, read> weights: array<${n}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${i}>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> inputTile: array<${n}, ${a}>;
${e?`var<workgroup> weightTile: array<${n}, ${u}>;`:""}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let localLinear = localId.y * 8u + localId.x;
  for (
    var loadIndex = localLinear;
    loadIndex < ${a}u;
    loadIndex += 64u
  ) {
    let tilePixel = loadIndex / ${r}u;
    let inputBlock = loadIndex % ${r}u;
    let tileX = tilePixel % 10u;
    let tileY = tilePixel / 10u;
    let inputX = i32(workgroupId.x * 8u + tileX) - 1;
    let inputY = i32(workgroupId.y * 8u + tileY) - 1;
    var value = ${n}(0.0);
    if (
      inputX >= 0 && inputX < i32(params.inputWidth) &&
      inputY >= 0 && inputY < i32(params.inputHeight)
    ) {
      let inputIndex =
        (u32(inputY) * params.inputWidth + u32(inputX)) *
        ${r}u + inputBlock;
      value = inputData[inputIndex];
    }
    inputTile[loadIndex] = value;
  }

${e?`  for (
    var loadIndex = localLinear;
    loadIndex < ${u}u;
    loadIndex += 64u
  ) {
    weightTile[loadIndex] = weights[loadIndex];
  }

`:""}  // Out-of-range invocations must reach this barrier before returning.
  workgroupBarrier();

  let outputInBounds =
    gid.x < params.outputWidth &&
    gid.y < params.outputHeight &&
    gid.z < params.outputBlocks;
  if (!outputInBounds) {
    return;
  }

  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    if (inputY < 0 || inputY >= i32(params.inputHeight)) {
      continue;
    }
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      if (inputX < 0 || inputX >= i32(params.inputWidth)) {
        continue;
      }
      let patchBase =
        ((localId.y + ky) * 10u + localId.x + kx) *
        ${r}u;
      for (var inputBlock = 0u; inputBlock < ${r}u; inputBlock++) {
        let weightBase =
          ((ky * 3u + kx) * ${r}u + inputBlock) * 4u;
        ${l}
      }
    }
  }

  let outputIndex =
    (gid.y * params.outputWidth + gid.x) * 1u + gid.z;
  outputData[outputIndex] = ${s};
}
`}function On(o){return o.op==="concat"?o.inputs:[o.input]}function zn(o){let t=new Map;for(let r of o.nodes)for(let e of On(r)){let n=t.get(e)??[];n.push(r),t.set(e,n)}return t}function kr(o,t,r){let e=o.get(t);if(!(e?.length!==1||e[0].op!==r))return e[0]}function ee(o,t={}){let r=o.spec,e=zn(r),n=new Map(r.nodes.map(p=>[p.id,p])),i=new Set,a=new Map,u=0,s=0;if(t.fuseConvPool!==!1)for(let p of r.nodes){if(p.op!=="conv2d"||p.activation!=="relu")continue;let c=kr(e,p.id,"maxPool2d");!c||c.size!==2||c.stride!==2||(i.add(p.id),a.set(c.id,{op:"fusedConvReluMaxPool2d",id:c.id,input:p.input,conv:p,pool:c}),u++)}if(t.fuseUpsampleConcatConv!==!1)for(let p of r.nodes){if(p.op!=="conv2d")continue;let c=n.get(p.input);if(c?.op!=="concat"||c.inputs.length!==2||kr(e,c.id,"conv2d")!==p)continue;let d=o.channelsByValue.get(c.inputs[0]);if(d===void 0||d%4!==0)continue;let f=c.inputs.map(m=>{let x=n.get(m);return x?.op==="upsample2d"&&x.scale===2&&x.mode==="nearest"&&kr(e,x.id,"concat")===c?{value:x.input,upsample:x}:{value:m}});if(f.filter(m=>m.upsample).length===1){i.add(c.id);for(let m of c.inputs){let x=n.get(m);x?.op==="upsample2d"&&i.add(x.id)}a.set(p.id,{op:"fusedUpsampleConcatConv2d",id:p.id,inputs:f,conv:p}),s++}}let l=[];for(let p of r.nodes){let c=a.get(p.id);c?l.push(c):i.has(p.id)||l.push(p)}return{spec:r,nodes:l,fusions:{convPool:u,upsampleConcatConv:s}}}function Rn(o){return o.op==="concat"?o.inputs:o.op==="fusedUpsampleConcatConv2d"?o.inputs.map(t=>t.value):[o.input]}function bi(o,t){return o.width===t.width&&o.height===t.height}function Tr(o,t,r,e){if(!Number.isInteger(t)||t<=0||!Number.isInteger(r)||r<=0)throw new Error(`Invalid model input size ${t}x${r}`);let n=ee(o,e),i={width:t,height:r,channels:o.inputChannels},a=new Map([[o.spec.input,i]]),u=[],s=(c,d)=>{let f=a.get(c);if(!f)throw new Error(`Planned node ${d} reads missing value ${c}`);return f};for(let c of n.nodes){let d;if(c.op==="conv2d"){let f=s(c.input,c.id);d={width:f.width,height:f.height,channels:o.convChannels.get(c.id).outputChannels}}else if(c.op==="maxPool2d"){let f=s(c.input,c.id);d={width:Math.ceil(f.width/2),height:Math.ceil(f.height/2),channels:f.channels}}else if(c.op==="upsample2d"){let f=s(c.input,c.id);d={width:f.width*2,height:f.height*2,channels:f.channels}}else if(c.op==="concat"){let f=c.inputs.map(h=>s(h,c.id));if(f.some(h=>!bi(h,f[0])))throw new Error(`Concat ${c.id} has mismatched spatial shapes`);d={width:f[0].width,height:f[0].height,channels:f.reduce((h,m)=>h+m.channels,0)}}else if(c.op==="fusedConvReluMaxPool2d"){let f=s(c.input,c.id);d={width:Math.ceil(f.width/2),height:Math.ceil(f.height/2),channels:o.convChannels.get(c.conv.id).outputChannels}}else{let f=c.inputs.map(h=>{let m=s(h.value,c.id);return h.upsample?{...m,width:m.width*2,height:m.height*2}:m});if(f.some(h=>!bi(h,f[0])))throw new Error(`Fused decoder ${c.id} has mismatched spatial shapes`);d={width:f[0].width,height:f[0].height,channels:o.convChannels.get(c.conv.id).outputChannels}}a.set(c.id,d),u.push(d)}let l=new Map;n.nodes.forEach((c,d)=>{for(let f of Rn(c))l.set(f,d)}),l.set(o.spec.output,n.nodes.length);let p=n.nodes.map((c,d)=>({node:c,outputShape:u[d],lastUse:l.get(c.id)??d}));return{...n,inputShape:i,valueShapes:a,plannedNodes:p}}var Gt=class{_stats=new Map;track(t,r){let e=this._stats.get(t);return e||(e={created:0,destroyed:0,live:0,peakLive:0,resources:new Set},this._stats.set(t,e)),e.resources.has(r)||(e.resources.add(r),e.created++,e.live++,e.peakLive=Math.max(e.peakLive,e.live)),r}release(t,r,e){if(!r)return!1;let n=this._stats.get(t);if(!n?.resources.delete(r))return!1;try{e()}finally{n.destroyed++,n.live--}return!0}snapshot(t=0){let r=0,e=0,n=0,i=0,a={};for(let[u,s]of this._stats){let l={created:s.created,destroyed:s.destroyed,live:s.live,peakLive:s.peakLive};a[u]=l,r+=l.live,e+=l.created,n+=l.destroyed,i+=l.peakLive}return{live:r,created:e,destroyed:n,peakLive:i,pending:t,byKind:a}}};var xi=new WeakMap;function Ln(o){let t=xi.get(o);return t||(t={ready:new Map,pending:new Map},xi.set(o,t)),t}var G=8,_i=8,L=8,J=L+2;function at(o){let[t,r]=o.workgroupSize;return{workgroupX:t,workgroupY:r,rowsPerThread:o.rowsPerThread,tileM:r*o.rowsPerThread,tileNBlocks:t,tileKBlocks:_i}}function Tt(o){let t=at(o),r=o.sharedLayout==="padded"||o.sharedLayout==="padded-input",e=o.sharedLayout==="padded"||o.sharedLayout==="padded-weights";return{input:t.tileM*t.tileKBlocks+(r?t.workgroupY:0),weights:t.tileKBlocks*t.tileNBlocks*(e?5:4)}}function Ne(o,t){return t.sharedLayout==="padded"||t.sharedLayout==="padded-input"?`(${o}) + (${o}) / ${t.rowsPerThread*_i}u`:o}function ki(o,t){return t.sharedLayout==="padded"||t.sharedLayout==="padded-weights"?`(${o}) + (${o}) / 4u`:o}function Ir(o,t){return Math.ceil(o/t)*t}function z(o){return Math.ceil(o/4)}function Un(o,t){return o.width*o.height*z(o.channels)*4*t}var re;function Ti(o){let t=o&32768?-1:1,r=o>>>10&31,e=o&1023;return r===0?t*e*2**-24:r===31?e===0?t*(1/0):NaN:t*(1+e/1024)*2**(r-15)}function Dn(){if(!re){re=new Float32Array(65536);for(let o=0;o<re.length;o++)re[o]=Ti(o)}return re}function yi(o){if(o.desc.dataType==="Float32")return new Float32Array(o.data.buffer,o.data.byteOffset,o.data.byteLength/4);let t=new Uint16Array(o.data.buffer,o.data.byteOffset,o.data.byteLength/2),r=new Float32Array(t.length);if(t.length<4096)for(let e=0;e<t.length;e++)r[e]=Ti(t[e]);else{let e=Dn();for(let n=0;n<t.length;n++)r[n]=e[t[n]]}return r}function Er(o,t,r,e){let n=Ir(r.byteLength,4),i=o.createBuffer({label:t,size:n,usage:e,mappedAtCreation:!0});return new Uint8Array(i.getMappedRange()).set(new Uint8Array(r.buffer,r.byteOffset,r.byteLength)),i.unmap(),i}function wi(o,t,r){let e=new Uint32Array(Ir(r.length,4));return e.set(r),Er(o,t,e,GPUBufferUsage.UNIFORM)}function Fn(o,t,r,e,n){let i=z(r.inputChannels),a=z(r.outputChannels),u=a*r.kernelHeight*r.kernelWidth*i*4*4,s=e==="fp16"&&r.weight.desc.dataType==="Float16",l=s?new Uint16Array(u):e==="fp16"?new H(u):new Float32Array(u),p=s?new Uint16Array(r.weight.data.buffer,r.weight.data.byteOffset,r.weight.data.byteLength/2):yi(r.weight);for(let f=0;f<a;f++)for(let h=0;h<r.kernelHeight;h++)for(let m=0;m<r.kernelWidth;m++)for(let x=0;x<i;x++)for(let b=0;b<4;b++){let g=f*4+b;for(let y=0;y<4;y++){let E=x*4+y,P=(n==="k-major"?(((h*r.kernelWidth+m)*i+x)*a+f)*16:(((f*r.kernelHeight+h)*r.kernelWidth+m)*i+x)*16)+y*4+b;if(g<r.outputChannels&&E<r.inputChannels){let I=((g*r.inputChannels+E)*r.kernelHeight+h)*r.kernelWidth+m;l[P]=p[I]}}}let c=new Float32Array(a*4);c.set(yi(r.bias));let d=Er(o,`oidn/${t}/weights/${e}/${n}`,l,GPUBufferUsage.STORAGE);try{return{weights:d,weightLayout:n,bias:Er(o,`oidn/${t}/bias`,c,GPUBufferUsage.STORAGE)}}catch(f){throw d.destroy(),f}}function U(o){return o==="fp16"?"vec4<f16>":"vec4<f32>"}function st(o){return o==="fp16"?`enable f16;
`:""}function ut(o,t){return t==="fp16"?`vec4<f16>(${o})`:o}function bt(o,t){return t==="relu"?`max(${o}, vec4<f32>(0.0))`:o}function ne(o,t,r){return r==="fp32"?`
let inputValue = vec4<f32>(${o});
let weightBase = ${t};
acc = fma(vec4<f32>(weights[weightBase]), vec4<f32>(inputValue.x), acc);
acc = fma(vec4<f32>(weights[weightBase + 1u]), vec4<f32>(inputValue.y), acc);
acc = fma(vec4<f32>(weights[weightBase + 2u]), vec4<f32>(inputValue.z), acc);
acc = fma(vec4<f32>(weights[weightBase + 3u]), vec4<f32>(inputValue.w), acc);
`:`
let inputValue = vec4<f16>(${o});
let weightBase = ${t};
var partial = vec4<f16>(0.0h);
partial = fma(weights[weightBase], vec4<f16>(inputValue.x), partial);
partial = fma(weights[weightBase + 1u], vec4<f16>(inputValue.y), partial);
partial = fma(weights[weightBase + 2u], vec4<f16>(inputValue.z), partial);
partial = fma(weights[weightBase + 3u], vec4<f16>(inputValue.w), partial);
acc += vec4<f32>(partial);
`}function Gn(o,t,r){let e=r==="fp16"?"vec4<f16>":"vec4<f32>",n=r==="fp16"?`var partial = vec4<f16>(0.0h);
partial = fma(subgroupBroadcast(weights[weightBase], 0u), ${e}(inputValue.x), partial);
partial = fma(subgroupBroadcast(weights[weightBase + 1u], 0u), ${e}(inputValue.y), partial);
partial = fma(subgroupBroadcast(weights[weightBase + 2u], 0u), ${e}(inputValue.z), partial);
partial = fma(subgroupBroadcast(weights[weightBase + 3u], 0u), ${e}(inputValue.w), partial);
acc += vec4<f32>(partial);`:`acc = fma(subgroupBroadcast(weights[weightBase], 0u), vec4<f32>(inputValue.x), acc);
acc = fma(subgroupBroadcast(weights[weightBase + 1u], 0u), vec4<f32>(inputValue.y), acc);
acc = fma(subgroupBroadcast(weights[weightBase + 2u], 0u), vec4<f32>(inputValue.z), acc);
acc = fma(subgroupBroadcast(weights[weightBase + 3u], 0u), vec4<f32>(inputValue.w), acc);`;return`
let inputValue = ${e}(${o});
let weightBase = ${t};
${n}
`}function Ce(o,t,r){return o==="fp16"&&(t.loadMode==="packed-all"||r&&t.loadMode==="packed-weights")}function oe(o,t){return t?`bitcast<vec4<f16>>(${o})`:o}function Ei(o,t){let{rowsPerThread:r,tileNBlocks:e,tileKBlocks:n}=at(t),i=Ne(`tileSpatial * ${n}u + tileK`,t),a=`(tileK * ${e}u + localId.x) * ${t.sharedLayout==="padded"||t.sharedLayout==="padded-weights"?5:4}u`;if(t.accumulationOrder==="row-major"){let u=U(o),s=o==="fp16"?"partial":"acc[row]";return`
    for (var row = 0u; row < ${r}u; row++) {
      ${o==="fp16"?"var partial = vec4<f16>(0.0h);":""}
      let tileSpatial = localId.y * ${r}u + row;
      for (var tileK = 0u; tileK < ${n}u; tileK++) {
        let weightBase = ${a};
        let inputValue = inputTile[${i}];
        ${s} = fma(weightTile[weightBase], ${u}(inputValue.x), ${s});
        ${s} = fma(weightTile[weightBase + 1u], ${u}(inputValue.y), ${s});
        ${s} = fma(weightTile[weightBase + 2u], ${u}(inputValue.z), ${s});
        ${s} = fma(weightTile[weightBase + 3u], ${u}(inputValue.w), ${s});
      }
      ${o==="fp16"?"acc[row] += vec4<f32>(partial);":""}
    }
`}return o==="fp16"?`
    var partial: array<vec4<f16>, ${r}>;
    for (var row = 0u; row < ${r}u; row++) {
      partial[row] = vec4<f16>(0.0h);
    }
    for (var tileK = 0u; tileK < ${n}u; tileK++) {
      let weightBase =
        ${a};
      for (var row = 0u; row < ${r}u; row++) {
        let tileSpatial =
          localId.y * ${r}u + row;
        let inputValue =
          inputTile[${i}];
        partial[row] = fma(
          weightTile[weightBase],
          vec4<f16>(inputValue.x),
          partial[row]
        );
        partial[row] = fma(
          weightTile[weightBase + 1u],
          vec4<f16>(inputValue.y),
          partial[row]
        );
        partial[row] = fma(
          weightTile[weightBase + 2u],
          vec4<f16>(inputValue.z),
          partial[row]
        );
        partial[row] = fma(
          weightTile[weightBase + 3u],
          vec4<f16>(inputValue.w),
          partial[row]
        );
      }
    }
    for (var row = 0u; row < ${r}u; row++) {
      acc[row] += vec4<f32>(partial[row]);
    }
`:`
    for (var tileK = 0u; tileK < ${n}u; tileK++) {
      let weightBase =
        ${a};
      for (var row = 0u; row < ${r}u; row++) {
        let tileSpatial =
          localId.y * ${r}u + row;
        let inputValue =
          inputTile[${i}];
        acc[row] = fma(
          weightTile[weightBase],
          vec4<f32>(inputValue.x),
          acc[row]
        );
        acc[row] = fma(
          weightTile[weightBase + 1u],
          vec4<f32>(inputValue.y),
          acc[row]
        );
        acc[row] = fma(
          weightTile[weightBase + 2u],
          vec4<f32>(inputValue.z),
          acc[row]
        );
        acc[row] = fma(
          weightTile[weightBase + 3u],
          vec4<f32>(inputValue.w),
          acc[row]
        );
      }
    }
`}function Wn(o,t,r,e,n){let i=U(o),a=U(o),u=U(t),s=ut(bt("acc",r),t);return`${st(o)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}

@group(0) @binding(0) var<storage, read> inputData: array<${i}>;
@group(0) @binding(1) var<storage, read> weights: array<${a}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${u}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${G}, ${G}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight || gid.z >= ${n}u) {
    return;
  }
  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    if (inputY < 0 || inputY >= i32(params.inputHeight)) { continue; }
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      if (inputX < 0 || inputX >= i32(params.inputWidth)) { continue; }
      let pixelBase = (u32(inputY) * params.inputWidth + u32(inputX)) * ${e}u;
      for (var inputBlock = 0u; inputBlock < ${e}u; inputBlock++) {
        ${ne("inputData[pixelBase + inputBlock]",`((((gid.z * 3u + ky) * 3u + kx) * ${e}u + inputBlock) * 4u)`,o)}
      }
    }
  }
  let outputIndex = (gid.y * params.outputWidth + gid.x) * ${n}u + gid.z;
  outputData[outputIndex] = ${s};
}
`}function Xn(o,t,r,e,n){let i=U(o),a=U(o),u=U(t),s=ut(bt("acc",r),t);return`${st(o)}
enable subgroups;
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, read> inputData: array<${i}>;
@group(0) @binding(1) var<storage, read> weights: array<${a}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${u}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${G}, ${G}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let outputInBounds =
    gid.x < params.outputWidth && gid.y < params.outputHeight;
  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    let clampedY = u32(clamp(inputY, 0, i32(params.inputHeight) - 1));
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      let clampedX = u32(clamp(inputX, 0, i32(params.inputWidth) - 1));
      let inputInBounds =
        outputInBounds && inputX >= 0 && inputY >= 0 &&
        inputX < i32(params.inputWidth) && inputY < i32(params.inputHeight);
      let pixelBase =
        (clampedY * params.inputWidth + clampedX) * ${e}u;
      for (var inputBlock = 0u; inputBlock < ${e}u; inputBlock++) {
        ${Gn(`select(${i}(0.0), inputData[pixelBase + inputBlock], inputInBounds)`,`((((gid.z * 3u + ky) * 3u + kx) * ${e}u + inputBlock) * 4u)`,o)}
      }
    }
  }
  if (outputInBounds) {
    let outputIndex =
      (gid.y * params.outputWidth + gid.x) * ${n}u + gid.z;
    outputData[outputIndex] = ${s};
  }
}
`}function Yn(o,t,r,e,n){let i=U(o),a=U(t),u=ut(bt("acc",r),t),s=J*J*e,l=L*L;return`${st(o)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, read> inputData: array<${i}>;
@group(0) @binding(1) var<storage, read> weights: array<${i}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${a}>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> inputPatch: array<${i}, ${s}>;

@compute @workgroup_size(${L}, ${L}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let localLinear =
    localId.y * ${L}u + localId.x;
  for (
    var loadIndex = localLinear;
    loadIndex < ${s}u;
    loadIndex += ${l}u
  ) {
    let patchPixel = loadIndex / ${e}u;
    let inputBlock = loadIndex % ${e}u;
    let patchX = patchPixel % ${J}u;
    let patchY = patchPixel / ${J}u;
    let inputX =
      i32(workgroupId.x * ${L}u + patchX) - 1;
    let inputY =
      i32(workgroupId.y * ${L}u + patchY) - 1;
    var value = ${i}(0.0);
    if (
      inputX >= 0 && inputX < i32(params.inputWidth) &&
      inputY >= 0 && inputY < i32(params.inputHeight)
    ) {
      let inputIndex =
        (u32(inputY) * params.inputWidth + u32(inputX)) *
        ${e}u + inputBlock;
      value = inputData[inputIndex];
    }
    inputPatch[loadIndex] = value;
  }
  workgroupBarrier();

  let outputX =
    workgroupId.x * ${L}u + localId.x;
  let outputY =
    workgroupId.y * ${L}u + localId.y;
  let outputBlock = workgroupId.z;
  if (
    outputX >= params.outputWidth || outputY >= params.outputHeight ||
    outputBlock >= ${n}u
  ) {
    return;
  }

  var acc = bias[outputBlock];
  for (var ky = 0u; ky < 3u; ky++) {
    for (var kx = 0u; kx < 3u; kx++) {
      let patchBase =
        ((localId.y + ky) * ${J}u + localId.x + kx) *
        ${e}u;
      for (var inputBlock = 0u; inputBlock < ${e}u; inputBlock++) {
        ${ne("inputPatch[patchBase + inputBlock]",`((((outputBlock * 3u + ky) * 3u + kx) * ${e}u + inputBlock) * 4u)`,o)}
      }
    }
  }
  let outputIndex =
    (outputY * params.outputWidth + outputX) * ${n}u + outputBlock;
  outputData[outputIndex] = ${u};
}
`}function Ii(o,t,r,e){let{workgroupX:n,workgroupY:i,tileM:a,tileKBlocks:u}=at(r),s=t?"params.outputWidth":"params.inputWidth",l=t?"params.outputHeight":"params.inputHeight",p=r.addressMode==="base-offset",c=e?e.blocks.map((f,h)=>`cachedBase${h}[load] = (${h===e.upsampled?"y / 2u":"y"} * params.source${h}Width + ${h===e.upsampled?"x / 2u":"x"}) * ${f}u;`).join(`
    `):`cachedBase0[load] = (y * params.inputWidth + x) * ${o}u;`,d=a*u/(n*i);return`
  ${p?`var cachedBase0: array<u32, ${d}>;
  ${e?`var cachedBase1: array<u32, ${d}>;`:""}`:`var cachedX: array<u32, ${d}>;
  var cachedY: array<u32, ${d}>;`}
  var cachedMask: array<u32, ${d}>;
  for (var load = 0u; load < ${d}u; load++) {
    let loadIndex = localLinear + load * ${n*i}u;
    let spatial = workgroupId.x * ${a}u + loadIndex / ${u}u;
    let x = spatial % params.outputWidth;
    let y = spatial / params.outputWidth;
    ${p?c:`cachedX[load] = x;
    cachedY[load] = y;`}
    let columns =
      select(0u, 0x049u, x > 0u && x - 1u < ${s}) |
      select(0u, 0x092u, x < ${s}) |
      select(0u, 0x124u, x + 1u < ${s});
    let rows =
      select(0u, 0x007u, y > 0u && y - 1u < ${l}) |
      select(0u, 0x038u, y < ${l}) |
      select(0u, 0x1c0u, y + 1u < ${l});
    cachedMask[load] = select(0u, columns & rows, spatial < spatialCount)${p&&e?" | ((x & 1u) << 9u) | ((y & 1u) << 10u)":""};
  }
  var channelBlock = (localLinear % ${u}u) % ${o}u;
  var filterPosition = (localLinear % ${u}u) / ${o}u;
`}function Ai(o,t){let{tileKBlocks:r}=at(t);return`
    channelBlock += ${r%o}u;
    let carry = channelBlock >= ${o}u;
    channelBlock -= select(0u, ${o}u, carry);
    filterPosition += ${Math.floor(r/o)}u + select(0u, 1u, carry);
`}function Me(o,t,r){let{workgroupX:e,workgroupY:n,tileM:i,tileKBlocks:a}=at(r);return`
    let inputBlock = channelBlock;
    let kernelY = filterPosition / 3u;
    let kernelX = filterPosition % 3u;
    for (var load = 0u; load < ${i*a/(e*n)}u; load++) {
      let loadIndex = localLinear + load * ${e*n}u;
      var value = ${o}(0.0);
      if (filterPosition < 9u && (cachedMask[load] & (1u << filterPosition)) != 0u) {
        ${r.addressMode==="base-offset"?"":`let inputX = i32(cachedX[load]) + i32(kernelX) - 1;
        let inputY = i32(cachedY[load]) + i32(kernelY) - 1;`}
        ${t}
      }
      inputTile[${Ne("loadIndex",r)}] = value;
    }
`}function qn(o,t,r,e,n,i){let{workgroupX:a,workgroupY:u,rowsPerThread:s,tileM:l,tileNBlocks:p,tileKBlocks:c}=at(i),{addressMode:d,weightLayout:f}=i,h=U(o),m=U(t),x=Ce(o,i,!1),b=Ce(o,i,!0),g=x?"vec2<u32>":h,y=b?"vec2<u32>":h,E=ut(bt("acc",r),t),v=a*u,P=l*c,I=c*p*4;return`${st(o)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, read> inputData: array<${g}>;
@group(0) @binding(1) var<storage, read> weights: array<${y}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${m}>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> inputTile: array<${h}, ${Tt(i).input}>;
var<workgroup> weightTile: array<${h}, ${Tt(i).weights}>;

@compute @workgroup_size(${a}, ${u}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let spatialBase =
    workgroupId.x * ${l}u +
    localId.y * ${s}u;
  let outputBlock =
    workgroupId.y * ${p}u + localId.x;
  let spatialCount = params.outputWidth * params.outputHeight;
  var acc: array<vec4<f32>, ${s}>;
  if (outputBlock < ${n}u) {
    for (var row = 0u; row < ${s}u; row++) {
      acc[row] = bias[outputBlock];
    }
  }

  let localLinear =
    localId.y * ${a}u + localId.x;
  ${d!=="analytic"?Ii(e,!1,i):""}
  let totalK = ${e*9}u;
  for (var kBase = 0u; kBase < totalK; kBase += ${c}u) {
    ${d!=="analytic"?Me(h,`
        ${d==="base-offset"?`let offset = (i32(kernelY) - 1) * i32(params.inputWidth) + i32(kernelX) - 1;
        let inputIndex = cachedBase0[load] + u32(offset * ${e}) + inputBlock;`:`let inputIndex = (u32(inputY) * params.inputWidth + u32(inputX)) *
          ${e}u + inputBlock;`}
        value = ${oe("inputData[inputIndex]",x)};
    `,i):`
    for (
      var loadIndex = localLinear;
      loadIndex < ${P}u;
      loadIndex += ${v}u
    ) {
      let tileSpatial = loadIndex / ${c}u;
      let tileK = loadIndex % ${c}u;
      let inputSpatialIndex =
        workgroupId.x * ${l}u + tileSpatial;
      let kIndex = kBase + tileK;
      var value = ${h}(0.0);
      if (inputSpatialIndex < spatialCount && kIndex < totalK) {
        let outputY = inputSpatialIndex / params.outputWidth;
        let outputX = inputSpatialIndex % params.outputWidth;
        let inputBlock = kIndex % ${e}u;
        let kernelIndex = kIndex / ${e}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let inputY = i32(outputY) + i32(kernelY) - 1;
        let inputX = i32(outputX) + i32(kernelX) - 1;
        if (
          inputY >= 0 && inputY < i32(params.inputHeight) &&
          inputX >= 0 && inputX < i32(params.inputWidth)
        ) {
          let inputIndex =
            (u32(inputY) * params.inputWidth + u32(inputX)) *
            ${e}u + inputBlock;
          value = ${oe("inputData[inputIndex]",x)};
        }
      }
      inputTile[${Ne("loadIndex",i)}] = value;
    }
    `}

    for (
      var loadIndex = localLinear;
      loadIndex < ${I}u;
      loadIndex += ${v}u
    ) {
      let tileK = loadIndex / ${p*4}u;
      let outputRemainder = loadIndex % ${p*4}u;
      let tileOutputBlock = outputRemainder / 4u;
      let outputLane = outputRemainder % 4u;
      let loadedOutputBlock =
        workgroupId.y * ${p}u + tileOutputBlock;
      let kIndex = kBase + tileK;
      var value = ${h}(0.0);
      if (loadedOutputBlock < ${n}u && kIndex < totalK) {
        ${f==="k-major"?`
        let weightIndex = (kIndex * ${n}u + loadedOutputBlock) * 4u + outputLane;
        `:d!=="analytic"?`
        let weightIndex = (loadedOutputBlock * ${e*9}u + kIndex) * 4u + outputLane;
        `:`
        let inputBlock = kIndex % ${e}u;
        let kernelIndex = kIndex / ${e}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let weightIndex =
          ((((loadedOutputBlock * 3u + kernelY) * 3u + kernelX) *
            ${e}u + inputBlock) * 4u + outputLane);
        `}
        value = ${oe("weights[weightIndex]",b)};
      }
      weightTile[${ki("loadIndex",i)}] = value;
    }

    workgroupBarrier();
    ${Ei(o,i)}
    workgroupBarrier();
    ${d!=="analytic"?Ai(e,i):""}
  }

  if (outputBlock < ${n}u) {
    for (var row = 0u; row < ${s}u; row++) {
      let spatialIndex = spatialBase + row;
      if (spatialIndex < spatialCount) {
        let outputIndex = spatialIndex * ${n}u + outputBlock;
        outputData[outputIndex] = ${E.replaceAll("acc","acc[row]")};
      }
    }
  }
}
`}function Vn(o,t,r,e){let n=U(o),i=bt("acc",t);return`${st(o)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, read> inputData: array<${n}>;
@group(0) @binding(1) var<storage, read> weights: array<${n}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${n}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${G}, ${G}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight || gid.z >= ${e}u) {
    return;
  }
  var pooled = vec4<f32>(-3.402823466e+38);
  for (var py = 0u; py < 2u; py++) {
    let centerY = gid.y * 2u + py;
    if (centerY >= params.inputHeight) { continue; }
    for (var px = 0u; px < 2u; px++) {
      let centerX = gid.x * 2u + px;
      if (centerX >= params.inputWidth) { continue; }
      var acc = bias[gid.z];
      for (var ky = 0u; ky < 3u; ky++) {
        let inputY = i32(centerY) + i32(ky) - 1;
        if (inputY < 0 || inputY >= i32(params.inputHeight)) { continue; }
        for (var kx = 0u; kx < 3u; kx++) {
          let inputX = i32(centerX) + i32(kx) - 1;
          if (inputX < 0 || inputX >= i32(params.inputWidth)) { continue; }
          let pixelBase = (u32(inputY) * params.inputWidth + u32(inputX)) * ${r}u;
          for (var inputBlock = 0u; inputBlock < ${r}u; inputBlock++) {
            ${ne("inputData[pixelBase + inputBlock]",`((((gid.z * 3u + ky) * 3u + kx) * ${r}u + inputBlock) * 4u)`,o)}
          }
        }
      }
      pooled = max(pooled, ${i});
    }
  }
  let outputIndex = (gid.y * params.outputWidth + gid.x) * ${e}u + gid.z;
  outputData[outputIndex] = ${ut("pooled",o)};
}
`}function Hn(o,t,r){let e=U(o);return`${st(o)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, read> inputData: array<${e}>;
@group(0) @binding(1) var<storage, read_write> outputData: array<${e}>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(${G}, ${G}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>${r?`,
  @builtin(num_workgroups) groupCount: vec3<u32>`:""}
) {
  ${r?`let linearX = gid.x + gid.z * groupCount.x * ${G}u;
  let outputBlock = linearX % ${t}u;
  let outputX = linearX / ${t}u;`:`let outputBlock = gid.z;
  let outputX = gid.x;`}
  if (
    outputX >= params.outputWidth ||
    gid.y >= params.outputHeight ||
    outputBlock >= ${t}u
  ) {
    return;
  }
  var pooled = vec4<f32>(-3.402823466e+38);
  for (var py = 0u; py < 2u; py++) {
    let inputY = gid.y * 2u + py;
    if (inputY >= params.inputHeight) { continue; }
    for (var px = 0u; px < 2u; px++) {
      let inputX = outputX * 2u + px;
      if (inputX >= params.inputWidth) { continue; }
      let inputIndex =
        (inputY * params.inputWidth + inputX) * ${t}u + outputBlock;
      pooled = max(pooled, vec4<f32>(inputData[inputIndex]));
    }
  }
  let outputIndex =
    (gid.y * params.outputWidth + outputX) * ${t}u + outputBlock;
  outputData[outputIndex] = ${ut("pooled",o)};
}
`}function jn(o,t,r,e,n,i,a){let{workgroupX:u,workgroupY:s,rowsPerThread:l,tileM:p,tileNBlocks:c,tileKBlocks:d}=at(a),{addressMode:f,weightLayout:h}=a,m=U(o),x=U(t),b=Ce(o,a,!1),g=Ce(o,a,!0),y=b?"vec2<u32>":m,E=g?"vec2<u32>":m,v=e[0]+e[1],P=ut(bt("acc[row]",r),t),I=u*s,$=p*d,k=d*c*4,C=(R,$t)=>`
          {
            let sourceBlock = ${$t};
            ${f==="base-offset"?`let dx = ${R===n?"(i32((cachedMask[load] >> 9u) & 1u) + i32(kernelX) - 1) >> 1u":"i32(kernelX) - 1"};
            let dy = ${R===n?"(i32((cachedMask[load] >> 10u) & 1u) + i32(kernelY) - 1) >> 1u":"i32(kernelY) - 1"};
            let offset = (dy * i32(params.source${R}Width) + dx) * ${e[R]};
            let sourceIndex = cachedBase${R}[load] + u32(offset) + sourceBlock;`:`let sourceX = ${R===n?"u32(inputX) / 2u":"u32(inputX)"};
            let sourceY = ${R===n?"u32(inputY) / 2u":"u32(inputY)"};
            let sourceIndex =
              (sourceY * params.source${R}Width + sourceX) *
              ${e[R]}u + sourceBlock;`}
            value = ${oe(`input${R}[sourceIndex]`,b)};
          }`;return`${st(o)}
struct Params {
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
  inputBlocks: u32,
  source0Width: u32,
  source0Height: u32,
  source1Width: u32,
  source1Height: u32,
}
@group(0) @binding(0) var<storage, read> input0: array<${y}>;
@group(0) @binding(1) var<storage, read> input1: array<${y}>;
@group(0) @binding(2) var<storage, read> weights: array<${E}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${x}>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> inputTile: array<${m}, ${Tt(a).input}>;
var<workgroup> weightTile: array<${m}, ${Tt(a).weights}>;

@compute @workgroup_size(${u}, ${s}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let spatialBase =
    workgroupId.x * ${p}u +
    localId.y * ${l}u;
  let outputBlock =
    workgroupId.y * ${c}u + localId.x;
  let spatialCount = params.outputWidth * params.outputHeight;
  var acc: array<vec4<f32>, ${l}>;
  if (outputBlock < ${i}u) {
    for (var row = 0u; row < ${l}u; row++) {
      acc[row] = bias[outputBlock];
    }
  }

  let localLinear =
    localId.y * ${u}u + localId.x;
  ${f!=="analytic"?Ii(v,!0,a,{blocks:e,upsampled:n}):""}
  let totalK = ${v*9}u;
  for (var kBase = 0u; kBase < totalK; kBase += ${d}u) {
    ${f!=="analytic"?a.decoderLoad==="source-first"?`
    if (channelBlock < ${e[0]}u) {
      ${Me(m,C(0,"inputBlock"),a)}
    } else {
      ${Me(m,C(1,`inputBlock - ${e[0]}u`),a)}
    }
    `:Me(m,`
        if (inputBlock < ${e[0]}u) {
          ${C(0,"inputBlock")}
        } else {
          ${C(1,`inputBlock - ${e[0]}u`)}
        }
    `,a):`
    for (
      var loadIndex = localLinear;
      loadIndex < ${$}u;
      loadIndex += ${I}u
    ) {
      let tileSpatial = loadIndex / ${d}u;
      let tileK = loadIndex % ${d}u;
      let outputSpatialIndex =
        workgroupId.x * ${p}u + tileSpatial;
      let kIndex = kBase + tileK;
      var value = ${m}(0.0);
      if (outputSpatialIndex < spatialCount && kIndex < totalK) {
        let outputY = outputSpatialIndex / params.outputWidth;
        let outputX = outputSpatialIndex % params.outputWidth;
        let inputBlock = kIndex % ${v}u;
        let kernelIndex = kIndex / ${v}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let inputY = i32(outputY) + i32(kernelY) - 1;
        let inputX = i32(outputX) + i32(kernelX) - 1;
        if (
          inputY >= 0 && inputY < i32(params.outputHeight) &&
          inputX >= 0 && inputX < i32(params.outputWidth)
        ) {
          if (inputBlock < ${e[0]}u) {
            ${C(0,"inputBlock")}
          } else {
            ${C(1,`inputBlock - ${e[0]}u`)}
          }
        }
      }
      inputTile[${Ne("loadIndex",a)}] = value;
    }
    `}

    for (
      var loadIndex = localLinear;
      loadIndex < ${k}u;
      loadIndex += ${I}u
    ) {
      let tileK = loadIndex / ${c*4}u;
      let outputRemainder = loadIndex % ${c*4}u;
      let tileOutputBlock = outputRemainder / 4u;
      let outputLane = outputRemainder % 4u;
      let loadedOutputBlock =
        workgroupId.y * ${c}u + tileOutputBlock;
      let kIndex = kBase + tileK;
      var value = ${m}(0.0);
      if (loadedOutputBlock < ${i}u && kIndex < totalK) {
        ${h==="k-major"?`
        let weightIndex = (kIndex * ${i}u + loadedOutputBlock) * 4u + outputLane;
        `:f!=="analytic"?`
        let weightIndex = (loadedOutputBlock * ${v*9}u + kIndex) * 4u + outputLane;
        `:`
        let inputBlock = kIndex % ${v}u;
        let kernelIndex = kIndex / ${v}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let weightIndex =
          ((((loadedOutputBlock * 3u + kernelY) * 3u + kernelX) *
            ${v}u + inputBlock) * 4u + outputLane);
        `}
        value = ${oe("weights[weightIndex]",g)};
      }
      weightTile[${ki("loadIndex",a)}] = value;
    }

    workgroupBarrier();
    ${Ei(o,a)}
    workgroupBarrier();
    ${f!=="analytic"?Ai(v,a):""}
  }

  if (outputBlock < ${i}u) {
    for (var row = 0u; row < ${l}u; row++) {
      let spatialIndex = spatialBase + row;
      if (spatialIndex < spatialCount) {
        let outputIndex = spatialIndex * ${i}u + outputBlock;
        outputData[outputIndex] = ${P};
      }
    }
  }
}
`}function Kn(o,t,r,e,n,i){let a=U(o),u=U(t),s=e[0]+e[1],l=(c,d)=>{let f=c===n;return`
      {
        let sourceX = ${f?"u32(inputX) / 2u":"u32(inputX)"};
        let sourceY = ${f?"u32(inputY) / 2u":"u32(inputY)"};
        let sourcePixelBase = (sourceY * params.source${c}Width + sourceX) * ${e[c]}u;
        for (var sourceBlock = 0u; sourceBlock < ${e[c]}u; sourceBlock++) {
          let inputBlock = ${d}u + sourceBlock;
          ${ne(`input${c}[sourcePixelBase + sourceBlock]`,`((((gid.z * 3u + ky) * 3u + kx) * ${s}u + inputBlock) * 4u)`,o)}
        }
      }
`},p=ut(bt("acc",r),t);return`${st(o)}
struct Params {
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
  inputBlocks: u32,
  source0Width: u32,
  source0Height: u32,
  source1Width: u32,
  source1Height: u32,
}
@group(0) @binding(0) var<storage, read> input0: array<${a}>;
@group(0) @binding(1) var<storage, read> input1: array<${a}>;
@group(0) @binding(2) var<storage, read> weights: array<${a}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${u}>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(${G}, ${G}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight || gid.z >= ${i}u) {
    return;
  }
  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    if (inputY < 0 || inputY >= i32(params.outputHeight)) { continue; }
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      if (inputX < 0 || inputX >= i32(params.outputWidth)) { continue; }
      ${l(0,0)}
      ${l(1,e[0])}
    }
  }
  let outputIndex = (gid.y * params.outputWidth + gid.x) * ${i}u + gid.z;
  outputData[outputIndex] = ${p};
}
`}function Zn(o,t,r,e,n,i){let a=U(o),u=U(t),s=e[0]+e[1],l=J*J*s,p=L*L,c=ut(bt("acc",r),t),d=(f,h)=>`
      let sourceBlock = ${h};
      let sourceIndex =
        (${f===n?"u32(inputY) / 2u":"u32(inputY)"} * params.source${f}Width + ${f===n?"u32(inputX) / 2u":"u32(inputX)"}) *
        ${e[f]}u + sourceBlock;
      value = input${f}[sourceIndex];`;return`${st(o)}
struct Params {
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
  inputBlocks: u32,
  source0Width: u32,
  source0Height: u32,
  source1Width: u32,
  source1Height: u32,
}
@group(0) @binding(0) var<storage, read> input0: array<${a}>;
@group(0) @binding(1) var<storage, read> input1: array<${a}>;
@group(0) @binding(2) var<storage, read> weights: array<${a}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${u}>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> inputPatch: array<${a}, ${l}>;

@compute @workgroup_size(${L}, ${L}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let localLinear =
    localId.y * ${L}u + localId.x;
  for (
    var loadIndex = localLinear;
    loadIndex < ${l}u;
    loadIndex += ${p}u
  ) {
    let patchPixel = loadIndex / ${s}u;
    let inputBlock = loadIndex % ${s}u;
    let patchX = patchPixel % ${J}u;
    let patchY = patchPixel / ${J}u;
    let inputX =
      i32(workgroupId.x * ${L}u + patchX) - 1;
    let inputY =
      i32(workgroupId.y * ${L}u + patchY) - 1;
    var value = ${a}(0.0);
    if (
      inputX >= 0 && inputX < i32(params.outputWidth) &&
      inputY >= 0 && inputY < i32(params.outputHeight)
    ) {
      if (inputBlock < ${e[0]}u) {
        ${d(0,"inputBlock")}
      } else {
        ${d(1,`inputBlock - ${e[0]}u`)}
      }
    }
    inputPatch[loadIndex] = value;
  }
  workgroupBarrier();

  let outputX =
    workgroupId.x * ${L}u + localId.x;
  let outputY =
    workgroupId.y * ${L}u + localId.y;
  let outputBlock = workgroupId.z;
  if (
    outputX >= params.outputWidth || outputY >= params.outputHeight ||
    outputBlock >= ${i}u
  ) {
    return;
  }

  var acc = bias[outputBlock];
  for (var ky = 0u; ky < 3u; ky++) {
    for (var kx = 0u; kx < 3u; kx++) {
      let patchBase =
        ((localId.y + ky) * ${J}u + localId.x + kx) *
        ${s}u;
      for (var inputBlock = 0u; inputBlock < ${s}u; inputBlock++) {
        ${ne("inputPatch[patchBase + inputBlock]",`((((outputBlock * 3u + ky) * 3u + kx) * ${s}u + inputBlock) * 4u)`,o)}
      }
    }
  }
  let outputIndex =
    (outputY * params.outputWidth + outputX) * ${i}u + outputBlock;
  outputData[outputIndex] = ${c};
}
`}function vi(o,t){let r=U(o),e=Array.from({length:t},(u,s)=>`@group(0) @binding(${s}) var<storage, read> input${s}: array<vec4<f32>>;`).join(`
`),n=Array.from({length:t},(u,s)=>{let l=s*3;return`if (channel < ${l+3}u) { return input${s}[pixel][channel - ${l}u]; }`}).join(`
  `),i=t,a=t+1;return`${st(o)}
struct Params {
  width: u32,
  height: u32,
  outputBlocks: u32,
  inputChannels: u32,
}
${e}
@group(0) @binding(${i}) var<storage, read_write> outputData: array<${r}>;
@group(0) @binding(${a}) var<uniform> params: Params;

fn readChannel(pixel: u32, channel: u32) -> f32 {
  ${n}
  return 0.0;
}

@compute @workgroup_size(${G}, ${G}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height || gid.z >= params.outputBlocks) {
    return;
  }
  let pixel = gid.y * params.width + gid.x;
  let firstChannel = gid.z * 4u;
  let value = vec4<f32>(
    readChannel(pixel, firstChannel),
    readChannel(pixel, firstChannel + 1u),
    readChannel(pixel, firstChannel + 2u),
    readChannel(pixel, firstChannel + 3u)
  );
  outputData[pixel * params.outputBlocks + gid.z] = ${ut("value",o)};
}
`}function Jn(o){return o.op==="concat"?o.inputs:o.op==="fusedUpsampleConcatConv2d"?o.inputs.map(t=>t.value):[o.input]}function $i(o,t="auto"){let r=o.features.has("shader-f16");if(t==="fp16"&&!r)throw new Error("OIDN FP16 was requested but the GPUDevice does not have shader-f16 enabled");return t==="auto"?r?"fp16":"fp32":t}var ie=class{_device;precision;kernelSetting;gemm;maxSpatialInputBlocks;subgroupsAvailable;_model;_gemmByOutputBlocks=new Map;_packedConvs=new Map;_pipelineCache;_pipelinePromises;_executionCache=new Map;_retiredExecutions=new Set;_clock=0;_shapeCacheSize;_profileNextExecution=!1;_lastExecutionProfile;_profileOperations=0;_resources=new Gt;_disposed=!1;constructor(t,r,e={}){this._device=t;let n=Ln(t);this._pipelineCache=n.ready,this._pipelinePromises=n.pending,this.precision=$i(t,e.precision??"auto"),this.kernelSetting=e.kernel??"auto";let i=e.gemm?.workgroupSize??[8,8];if(this.gemm=Object.freeze({tilePolicy:e.gemm?.tilePolicy??(e.gemm?.workgroupSize?"fixed":"output-aligned"),decoderLoad:e.gemm?.decoderLoad??"per-load",poolLayout:e.gemm?.poolLayout??"channels",sharedLayout:e.gemm?.sharedLayout??(this.precision==="fp16"?"padded-input":"padded"),accumulationOrder:e.gemm?.accumulationOrder??"k-major",finalLayer:e.gemm?.finalLayer??"shared-auto",loadMode:e.gemm?.loadMode??"native",addressMode:e.gemm?.addressMode??"incremental",weightLayout:e.gemm?.weightLayout??"k-major",rowsPerThread:e.gemm?.rowsPerThread??8,workgroupSize:Object.freeze([i[0],i[1]])}),!["fixed","output-aligned"].includes(this.gemm.tilePolicy))throw new Error(`Unsupported GEMM tile policy: ${this.gemm.tilePolicy}`);if(!["per-load","source-first"].includes(this.gemm.decoderLoad))throw new Error(`Unsupported GEMM decoder load: ${this.gemm.decoderLoad}`);if(!["spatial","channels"].includes(this.gemm.poolLayout))throw new Error(`Unsupported GEMM pool layout: ${this.gemm.poolLayout}`);if(!["linear","padded","padded-input","padded-weights"].includes(this.gemm.sharedLayout))throw new Error(`Unsupported GEMM shared layout: ${this.gemm.sharedLayout}`);if(!["k-major","row-major"].includes(this.gemm.accumulationOrder))throw new Error(`Unsupported GEMM accumulation order: ${this.gemm.accumulationOrder}`);if(!["direct","shared-input","shared-input-weights","shared-auto"].includes(this.gemm.finalLayer))throw new Error(`Unsupported GEMM final layer: ${this.gemm.finalLayer}`);if(!["native","packed-weights","packed-all"].includes(this.gemm.loadMode))throw new Error(`Unsupported GEMM load mode: ${this.gemm.loadMode}`);if(!["analytic","incremental","base-offset"].includes(this.gemm.addressMode))throw new Error(`Unsupported GEMM address mode: ${this.gemm.addressMode}`);if(!["output-major","k-major"].includes(this.gemm.weightLayout))throw new Error(`Unsupported GEMM weight layout: ${this.gemm.weightLayout}`);let a=at(this.gemm),u=(Tt(this.gemm).input+Tt(this.gemm).weights)*4*(this.precision==="fp16"?2:4);if(![2,4,8].includes(a.rowsPerThread)||![4,8,16].includes(a.workgroupX)||![4,8].includes(a.workgroupY)||i.length!==2||a.workgroupX>t.limits.maxComputeWorkgroupSizeX||a.workgroupY>t.limits.maxComputeWorkgroupSizeY||a.workgroupX*a.workgroupY>t.limits.maxComputeInvocationsPerWorkgroup||u>t.limits.maxComputeWorkgroupStorageSize)throw new Error("Unsupported GEMM tile configuration for this GPUDevice");if(this.subgroupsAvailable=t.features.has("subgroups"),this.maxSpatialInputBlocks=this.precision==="fp16"&&t.limits.maxComputeInvocationsPerWorkgroup>=L*L&&t.limits.maxComputeWorkgroupSizeX>=L&&t.limits.maxComputeWorkgroupSizeY>=L?Math.floor(t.limits.maxComputeWorkgroupStorageSize/(J*J*4*2)):0,this._shapeCacheSize=Math.max(1,e.shapeCacheSize??2),r.inputChannels%3!==0||r.inputChannels<3||r.inputChannels>9)throw new Error(`Native OIDN expects 3, 6, or 9 input channels, got ${r.inputChannels}`);this._model={spec:r.spec,inputChannels:r.inputChannels,outputChannels:r.outputChannels,channelsByValue:new Map(r.channelsByValue),convChannels:new Map(r.convChannels)};for(let s of ee(this._model,{fuseConvPool:!1}).nodes)if(s.op!=="conv2d"&&s.op!=="maxPool2d"&&s.op!=="fusedConvReluMaxPool2d"&&s.op!=="fusedUpsampleConcatConv2d")throw new Error(`Native OIDN descriptor ${r.spec.id} leaves unsupported ${s.op} node ${s.id} after graph optimization`);try{for(let[s,l]of r.convTensors){let c=this._selectConvKernel(z(l.inputChannels),s===r.spec.output)==="implicit-gemm"?this.gemm.weightLayout:"output-major",d=Fn(t,s,l,this.precision,c);this._resources.track("gpu-buffer",d.weights),this._resources.track("gpu-buffer",d.bias),this._packedConvs.set(s,d)}}catch(s){for(let l of this._packedConvs.values())this._releaseBuffer(l.weights),this._releaseBuffer(l.bias);throw this._packedConvs.clear(),s}}_pipeline(t,r){let e=this._pipelineCache.get(t);return e||(e=this._device.createComputePipeline({label:`oidn/${t}`,layout:"auto",compute:{module:this._device.createShaderModule({label:`oidn/${t}`,code:r}),entryPoint:"main"}}),this._pipelineCache.set(t,e)),e}_pipelineAsync(t,r){let e=this._pipelineCache.get(t);if(e)return Promise.resolve(e);let n=this._pipelinePromises.get(t);if(n)return n;let i=this._device.createComputePipelineAsync({label:`oidn/${t}`,layout:"auto",compute:{module:this._device.createShaderModule({label:`oidn/${t}`,code:r}),entryPoint:"main"}}).then(a=>(this._pipelineCache.set(t,a),this._pipelinePromises.delete(t),a),a=>{throw this._pipelinePromises.delete(t),a});return this._pipelinePromises.set(t,i),i}_nodePipelineSpec(t,r){if(t.op==="conv2d"){let e=r?"fp32":this.precision,n=z(this._model.convChannels.get(t.id).inputChannels),i=z(this._model.convChannels.get(t.id).outputChannels),a=this._gemmForOutput(i),u=this._selectConvKernel(n,r),s=a.finalLayer==="shared-input-weights"||a.finalLayer==="shared-auto"&&_r(this.precision,n,!0)<=this._device.limits.maxComputeWorkgroupStorageSize;return r&&this._model.convChannels.get(t.id).outputChannels===3&&(this.kernelSetting==="auto"||this.kernelSetting==="implicit-gemm")&&a.finalLayer!=="direct"&&this._device.limits.maxComputeWorkgroupSizeX>=8&&this._device.limits.maxComputeWorkgroupSizeY>=8&&this._device.limits.maxComputeInvocationsPerWorkgroup>=64&&_r(this.precision,n,s)<=this._device.limits.maxComputeWorkgroupStorageSize?{key:`conv-final-rgb/${this.precision}/${t.activation}/in${n}/weights-${s?"shared":"storage"}`,kernel:"direct",code:gi(this.precision,t.activation,n,s)}:{key:`conv-${u}/${this.precision}/${e}/${t.activation}/in${n}/out${i}`+(u==="implicit-gemm"?`/address-${a.addressMode}/weights-${a.weightLayout}-v1/tile-${a.workgroupSize.join("x")}-r${a.rowsPerThread}/loads-${a.loadMode}/shared-${a.sharedLayout}/acc-${a.accumulationOrder}`:""),kernel:u,code:u==="implicit-gemm"?qn(this.precision,e,t.activation,n,i,a):u==="spatial"?Yn(this.precision,e,t.activation,n,i):u==="subgroup"?Xn(this.precision,e,t.activation,n,i):Wn(this.precision,e,t.activation,n,i)}}if(t.op==="maxPool2d"){let e=z(this._model.channelsByValue.get(t.id)),n=this._coalescedPool();return{key:`max-pool/${this.precision}/out${e}/${n?"channels":"spatial"}`,kernel:"direct",code:Hn(this.precision,e,n)}}if(t.op==="fusedConvReluMaxPool2d"){let e=z(this._model.convChannels.get(t.conv.id).inputChannels),n=z(this._model.convChannels.get(t.conv.id).outputChannels);return{key:`conv-pool/${this.precision}/${t.conv.activation}/in${e}/out${n}`,kernel:"direct",code:Vn(this.precision,t.conv.activation,e,n)}}if(t.op==="fusedUpsampleConcatConv2d"){if(t.inputs.length!==2)throw new Error(`Native fused decoder ${t.id} requires two inputs`);let e=t.inputs.map(d=>z(this._model.channelsByValue.get(d.value))),n=t.inputs.findIndex(d=>d.upsample);if(n!==0&&n!==1)throw new Error(`Native fused decoder ${t.id} has no upsample input`);let i=e[0]+e[1],a=r?"fp32":this.precision,u=this._selectConvKernel(i,r),s=u==="subgroup"?"direct":u,l=z(this._model.convChannels.get(t.conv.id).outputChannels),p=this._gemmForOutput(l);return{key:`decoder-${s}/${this.precision}/${a}/${t.conv.activation}/${e.join("+")}/out${l}/up${n}`+(s==="implicit-gemm"?`/address-${p.addressMode}/weights-${p.weightLayout}-v1/tile-${p.workgroupSize.join("x")}-r${p.rowsPerThread}/loads-${p.loadMode}/shared-${p.sharedLayout}/acc-${p.accumulationOrder}/decoder-${p.decoderLoad}`:""),kernel:s,code:s==="implicit-gemm"?jn(this.precision,a,t.conv.activation,e,n,l,p):s==="spatial"?Zn(this.precision,a,t.conv.activation,e,n,l):Kn(this.precision,a,t.conv.activation,e,n,l)}}throw new Error(`Native OIDN does not implement unfused ${t.op} node ${t.id}`)}_gemmForOutput(t){if(this.gemm.tilePolicy!=="output-aligned"||this.gemm.workgroupSize[0]!==8||t<=0||t%16!==0)return this.gemm;let r=this._gemmByOutputBlocks.get(t);if(r)return r;let e=Object.freeze({...this.gemm,workgroupSize:Object.freeze([16,this.gemm.workgroupSize[1]])}),n=at(e),i=Tt(e),a=this._device.limits,s=n.workgroupX<=a.maxComputeWorkgroupSizeX&&n.workgroupY<=a.maxComputeWorkgroupSizeY&&n.workgroupX*n.workgroupY<=a.maxComputeInvocationsPerWorkgroup&&(i.input+i.weights)*4*(this.precision==="fp16"?2:4)<=a.maxComputeWorkgroupStorageSize?e:this.gemm;return this._gemmByOutputBlocks.set(t,s),s}_coalescedPool(){return this.gemm.poolLayout==="channels"&&(this.kernelSetting==="auto"||this.kernelSetting==="implicit-gemm")}_selectConvKernel(t,r){let e=this.precision==="fp16"&&t<=this.maxSpatialInputBlocks;return this.kernelSetting==="direct"?"direct":this.kernelSetting==="spatial"?e?"spatial":"direct":this.kernelSetting==="implicit-gemm"?r?"direct":"implicit-gemm":this.kernelSetting==="subgroup"?this.subgroupsAvailable?"subgroup":"direct":r?"direct":"implicit-gemm"}_nodePipeline(t,r){let{key:e,code:n}=this._nodePipelineSpec(t,r);return this._pipeline(e,n)}async prepare(){if(this._disposed)throw new Error("Native OIDN executor is disposed");let t=ee(this._model,{fuseConvPool:!1}),r=this._model.inputChannels/3,e=[{key:`pack/${this.precision}/${r}`,code:vi(this.precision,r)},...t.nodes.map(n=>this._nodePipelineSpec(n,n.id===t.spec.output))];await Promise.all(e.map(({key:n,code:i})=>this._pipelineAsync(n,i)))}_createExecution(t,r){let e=Tr(this._model,t,r,{fuseConvPool:!1}),n=new Map,i=[],a=new Map;e.nodes.forEach((l,p)=>{for(let c of Jn(l))a.set(c,p)}),a.set(e.spec.output,e.nodes.length);let u=[],s=l=>(u.push(l),this._resources.track("gpu-buffer",l));try{let l=(g,y,E,v)=>{for(let $ of i)$.activeValue&&(a.get($.activeValue)??-1)<v&&($.activeValue=void 0);let P=Un(y,E),I=i.filter($=>!$.activeValue&&$.capacity>=P).sort(($,k)=>$.capacity-k.capacity)[0];I||(I={buffer:s(this._device.createBuffer({label:`oidn/activation/${t}x${r}/${i.length}`,size:Ir(P,4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})),capacity:P},i.push(I)),I.activeValue=g,n.set(g,I.buffer)};l(e.spec.input,e.inputShape,this.precision==="fp16"?2:4,-1),e.plannedNodes.forEach(({node:g,outputShape:y},E)=>{let v=g.id===e.spec.output;l(g.id,y,v||this.precision==="fp32"?4:2,E)});let p=this._model.inputChannels/3,c=`pack/${this.precision}/${p}`,d=this._pipeline(c,vi(this.precision,p)),f=[],h=[],m=[],x=[];e.plannedNodes.forEach(({node:g,outputShape:y},E)=>{let v=g.id===e.spec.output,P=this._nodePipelineSpec(g,v),I=this._pipeline(P.key,P.code);f.push(I),h.push(P.kernel??"direct");let $=n.get(g.id),k,C,R;if(g.op==="conv2d"){let W=e.valueShapes.get(g.input);R=g.id,C=[W.width,W.height,y.width,y.height,z(W.channels),z(y.channels)];let K=this._packedConvs.get(R);k=[{binding:0,resource:{buffer:n.get(g.input)}},{binding:1,resource:{buffer:K.weights}},{binding:2,resource:{buffer:K.bias}},{binding:3,resource:{buffer:$}}]}else if(g.op==="maxPool2d"){let W=e.valueShapes.get(g.input);C=[W.width,W.height,y.width,y.height,z(y.channels)],k=[{binding:0,resource:{buffer:n.get(g.input)}},{binding:1,resource:{buffer:$}}]}else if(g.op==="fusedConvReluMaxPool2d"){let W=e.valueShapes.get(g.input);R=g.conv.id,C=[W.width,W.height,y.width,y.height,z(W.channels),z(y.channels)];let K=this._packedConvs.get(R);k=[{binding:0,resource:{buffer:n.get(g.input)}},{binding:1,resource:{buffer:K.weights}},{binding:2,resource:{buffer:K.bias}},{binding:3,resource:{buffer:$}}]}else if(g.op==="fusedUpsampleConcatConv2d"){R=g.conv.id;let W=e.valueShapes.get(g.inputs[0].value),K=e.valueShapes.get(g.inputs[1].value);C=[y.width,y.height,z(y.channels),z(this._model.convChannels.get(R).inputChannels),W.width,W.height,K.width,K.height];let Xt=this._packedConvs.get(R);k=[{binding:0,resource:{buffer:n.get(g.inputs[0].value)}},{binding:1,resource:{buffer:n.get(g.inputs[1].value)}},{binding:2,resource:{buffer:Xt.weights}},{binding:3,resource:{buffer:Xt.bias}},{binding:4,resource:{buffer:$}}]}else throw new Error(`Unexpected native node ${g.op}`);let $t=s(wi(this._device,`oidn/${g.id}/params/${t}x${r}`,C));x.push($t),k.push({binding:k.length,resource:{buffer:$t}}),m.push(this._device.createBindGroup({label:`oidn/${g.id}/bindings`,layout:I.getBindGroupLayout(0),entries:k}))});let b=s(wi(this._device,`oidn/input/params/${t}x${r}`,[t,r,z(this._model.inputChannels),this._model.inputChannels]));return x.push(b),{plan:e,valueBuffers:n,slots:i,nodeBindings:m,nodePipelines:f,nodeKernels:h,inputPipeline:d,inputUniform:b,ownedBuffers:x,lastUsed:++this._clock}}catch(l){for(let p of u)this._releaseBuffer(p);throw l}}_execution(t,r){if(this._disposed)throw new Error("Native OIDN executor is disposed");let e=`${t}x${r}`,n=this._executionCache.get(e);if(!n&&(n=this._createExecution(t,r),this._executionCache.set(e,n),this._executionCache.size>this._shapeCacheSize)){let i=[...this._executionCache.entries()].filter(([a])=>a!==e).sort((a,u)=>a[1].lastUsed-u[1].lastUsed)[0];i&&(this._executionCache.delete(i[0]),this._retiredExecutions.add(i[1]),this._device.queue.onSubmittedWorkDone().catch(()=>{}).then(()=>{this._retiredExecutions.delete(i[1]),this._destroyExecution(i[1])}))}return n.lastUsed=++this._clock,n}prewarm(t){for(let r of t)this._execution(r.width,r.height)}profileNextExecution(){return this._device.features.has("timestamp-query")?(this._profileNextExecution=!0,!0):!1}getLastExecutionProfile(){return this._lastExecutionProfile}execute(t,r,e){let n=this._model.inputChannels/3;if(t.length!==n)throw new Error(`Native OIDN expected ${n} input buffers, got ${t.length}`);let i=this._execution(r,e),a=["input-pack",...i.plan.nodes.map(h=>h.id)],u=this._profileNextExecution&&this._device.features.has("timestamp-query");this._profileNextExecution=!1;let s=a.length*2,l=u?this._resources.track("gpu-query-set",this._device.createQuerySet({type:"timestamp",count:s})):void 0,p=s*8,c,d;try{c=u?this._resources.track("gpu-buffer",this._device.createBuffer({label:`oidn/profile/resolve/${r}x${e}`,size:p,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC})):void 0,d=u?this._resources.track("gpu-buffer",this._device.createBuffer({label:`oidn/profile/readback/${r}x${e}`,size:p,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})):void 0}catch(h){throw this._releaseBuffer(d),this._releaseBuffer(c),this._releaseQuerySet(l),h}let f=(h,m)=>({label:h,...l?{timestampWrites:{querySet:l,beginningOfPassWriteIndex:m*2,endOfPassWriteIndex:m*2+1}}:{}});try{let h=this._device.createCommandEncoder({label:`oidn/native/${r}x${e}`}),m=t.map((b,g)=>({binding:g,resource:{buffer:b}}));m.push({binding:n,resource:{buffer:i.valueBuffers.get(i.plan.spec.input)}}),m.push({binding:n+1,resource:{buffer:i.inputUniform}});let x=this._device.createBindGroup({label:"oidn/input/bindings",layout:i.inputPipeline.getBindGroupLayout(0),entries:m});{let b=h.beginComputePass(f("oidn/input-pack",0));b.setPipeline(i.inputPipeline),b.setBindGroup(0,x),b.dispatchWorkgroups(Math.ceil(r/G),Math.ceil(e/G),z(this._model.inputChannels)),b.end()}i.plan.plannedNodes.forEach(({node:b,outputShape:g},y)=>{let E=h.beginComputePass(f(`oidn/${i.plan.nodes[y].id}`,y+1));if(E.setPipeline(i.nodePipelines[y]),E.setBindGroup(0,i.nodeBindings[y]),b.op==="maxPool2d"&&this._coalescedPool()){let v=Math.ceil(g.width*z(g.channels)/G),P=this._device.limits.maxComputeWorkgroupsPerDimension;E.dispatchWorkgroups(Math.min(v,P),Math.ceil(g.height/G),Math.ceil(v/P))}else if(i.nodeKernels[y]==="implicit-gemm"){let v=at(this._gemmForOutput(z(g.channels)));E.dispatchWorkgroups(Math.ceil(g.width*g.height/v.tileM),Math.ceil(z(g.channels)/v.tileNBlocks),1)}else E.dispatchWorkgroups(Math.ceil(g.width/G),Math.ceil(g.height/G),z(g.channels));E.end()}),l&&(h.resolveQuerySet(l,0,s,c,0),h.copyBufferToBuffer(c,0,d,0,p)),this._device.queue.submit([h.finish()])}catch(h){throw this._releaseBuffer(d),this._releaseBuffer(c),this._releaseQuerySet(l),h}return l&&(this._profileOperations++,this._lastExecutionProfile=(async()=>{try{await d.mapAsync(GPUMapMode.READ);let h=new BigUint64Array(d.getMappedRange()),m=a.map((x,b)=>({id:x,durationMs:Number(h[b*2+1]-h[b*2])/1e6}));return{totalMs:m.reduce((x,b)=>x+b.durationMs,0),layers:m}}finally{d.mapState==="mapped"&&d.unmap(),this._releaseQuerySet(l),this._releaseBuffer(c),this._releaseBuffer(d),this._profileOperations--}})()),i.valueBuffers.get(i.plan.spec.output)}async executeCPU(t,r,e){let n=r*e*this._model.inputChannels;if(t.length!==n)throw new Error(`Native OIDN CPU input has ${t.length} values, expected ${n}`);let i=this._execution(r,e),a=this._model.inputChannels/3,u=r*e;i.cpuInputBuffers||(i.cpuInputBuffers=Array.from({length:a},(d,f)=>{let h=this._device.createBuffer({label:`oidn/cpu-input/${r}x${e}/${f}`,size:u*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});return this._resources.track("gpu-buffer",h),i.ownedBuffers.push(h),h}),i.cpuReadbackBuffer=this._device.createBuffer({label:`oidn/cpu-readback/${r}x${e}`,size:u*16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),this._resources.track("gpu-buffer",i.cpuReadbackBuffer),i.ownedBuffers.push(i.cpuReadbackBuffer));for(let d=0;d<a;d++){let f=new Float32Array(u*4);for(let h=0;h<u;h++){let m=h*this._model.inputChannels+d*3,x=h*4;f[x]=t[m],f[x+1]=t[m+1],f[x+2]=t[m+2]}this._device.queue.writeBuffer(i.cpuInputBuffers[d],0,f)}let s=this.execute(i.cpuInputBuffers,r,e),l=this._device.createCommandEncoder({label:`oidn/cpu-readback/${r}x${e}`});l.copyBufferToBuffer(s,0,i.cpuReadbackBuffer,0,u*16),this._device.queue.submit([l.finish()]),await i.cpuReadbackBuffer.mapAsync(GPUMapMode.READ);let p=new Float32Array(i.cpuReadbackBuffer.getMappedRange()),c=new Float32Array(u*3);for(let d=0;d<u;d++)c[d*3]=p[d*4],c[d*3+1]=p[d*4+1],c[d*3+2]=p[d*4+2];return i.cpuReadbackBuffer.unmap(),c}_releaseBuffer(t){this._resources.release("gpu-buffer",t,()=>t.destroy())}_releaseQuerySet(t){this._resources.release("gpu-query-set",t,()=>t.destroy())}_destroyExecution(t){t.slots.forEach(r=>this._releaseBuffer(r.buffer)),t.ownedBuffers.forEach(r=>this._releaseBuffer(r))}getResourceInfo(){return this._resources.snapshot(this._retiredExecutions.size+this._profileOperations)}dispose(){if(!this._disposed){this._disposed=!0;for(let t of this._packedConvs.values())this._releaseBuffer(t.weights),this._releaseBuffer(t.bias);this._packedConvs.clear();for(let t of this._executionCache.values())this._destroyExecution(t);this._executionCache.clear();for(let t of this._retiredExecutions)this._destroyExecution(t);this._retiredExecutions.clear()}}};var Pi=new WeakMap;function Qn(o,t){let r=Pi.get(o);r||(r=new Map,Pi.set(o,r));let e=r.get(t);if(!e){let n=o.createShaderModule({label:`oidn/webnn/input-pack/${t}`,code:ra(t)}),i=o.createShaderModule({label:"oidn/webnn/output-unpack",code:oa()});e={input:o.createComputePipeline({label:`oidn/webnn/input-pack/${t}`,layout:"auto",compute:{module:n,entryPoint:"main"}}),output:o.createComputePipeline({label:"oidn/webnn/output-unpack",layout:"auto",compute:{module:i,entryPoint:"main"}})},r.set(t,e)}return e}var xt=8;function Bi(o,t){return Math.ceil(o/t)*t}function ta(o,t,r,e){let n=o.createBuffer({label:t,size:Bi(r.byteLength,4),usage:e,mappedAtCreation:!0});return new Uint8Array(n.getMappedRange()).set(new Uint8Array(r.buffer,r.byteOffset,r.byteLength)),n.unmap(),n}function Si(o,t,r){let e=new Uint32Array(Bi(r.length,4));return e.set(r),ta(o,t,e,GPUBufferUsage.UNIFORM)}function Ar(o,t,r,e){return!!o?.[t]?.[r]?.dataTypes?.includes?.(e)}function ea(o,t){if(t==="fp16"&&o.desc.dataType==="Float16")return new Uint8Array(o.data.buffer,o.data.byteOffset,o.data.byteLength);if(t==="fp32"&&o.desc.dataType==="Float32")return new Uint8Array(o.data.buffer,o.data.byteOffset,o.data.byteLength);let r=o.desc.dataType==="Float32"?new Float32Array(o.data.buffer,o.data.byteOffset,o.data.byteLength/4):new H(o.data.buffer,o.data.byteOffset,o.data.byteLength/2),e=t==="fp16"?new H(r):new Float32Array(r);return new Uint8Array(e.buffer,e.byteOffset,e.byteLength)}function ra(o){let t=Array.from({length:o},(e,n)=>`@group(0) @binding(${n}) var<storage, read> input${n}: array<vec4<f32>>;`).join(`
`),r=Array.from({length:o},(e,n)=>{let i=n*3;return`if (channel < ${i+3}u) {
      return input${n}[pixel][channel - ${i}u];
    }`}).join(`
  `);return`enable f16;
struct Params { width: u32, height: u32, channels: u32, padding: u32 }
${t}
@group(0) @binding(${o}) var<storage, read_write> outputData: array<f16>;
@group(0) @binding(${o+1}) var<uniform> params: Params;

fn readChannel(pixel: u32, channel: u32) -> f32 {
  ${r}
  return 0.0;
}

@compute @workgroup_size(${xt}, ${xt}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height || gid.z >= params.channels) {
    return;
  }
  let pixel = gid.y * params.width + gid.x;
  let outputIndex = (gid.z * params.height + gid.y) * params.width + gid.x;
  outputData[outputIndex] = f16(readChannel(pixel, gid.z));
}
`}function oa(){return`enable f16;
struct Params { width: u32, height: u32, padding0: u32, padding1: u32 }
@group(0) @binding(0) var<storage, read> inputData: array<f16>;
@group(0) @binding(1) var<storage, read_write> outputData: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(${xt}, ${xt}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let pixel = gid.y * params.width + gid.x;
  let plane = params.width * params.height;
  outputData[pixel] = vec4<f32>(
    f32(inputData[pixel]),
    f32(inputData[plane + pixel]),
    f32(inputData[plane * 2u + pixel]),
    0.0
  );
}
`}function ia(o,t){if(t==="fp32")throw new Error("OIDN WebNN GPU interop currently requires FP16 exportable tensors");if(!o.features.has("shader-f16"))throw new Error("OIDN WebNN requires shader-f16 on the shared GPUDevice");return"fp16"}function na(o,t,r){return r==="relu"?o.relu(t):t}var ae=class{_device;_model;precision;support;_context;_builderConstructor;_shapeCache=new Map;_shapePromises=new Map;_retiredExecutions=new Set;_pendingCreationCount=0;_shapeCacheSize;_clock=0;_inputPipeline;_outputPipeline;_resources=new Gt;_disposed=!1;constructor(t,r,e={}){this._device=t,this._model=r,this.precision=ia(t,e.precision??"auto"),this._shapeCacheSize=Math.max(1,e.shapeCacheSize??2),this.support={available:!1,fp16Conv:!1,gpuInterop:!1};let n=Qn(t,r.inputChannels/3);this._inputPipeline=n.input,this._outputPipeline=n.output}async prepare(){if(this._disposed)throw new Error("OIDN WebNN executor is disposed");let t=globalThis.navigator?.ml,r=globalThis.MLGraphBuilder;if(!t?.createContext||typeof r!="function")throw this.support.reason="WebNN is not exposed by this browser",new Error(this.support.reason);this._builderConstructor=r;try{try{this._context=await t.createContext({deviceType:"gpu",powerPreference:"high-performance"})}catch{this._context=await t.createContext({deviceType:"gpu"})}if(this._resources.track("ml-context",this._context),this._disposed)throw new Error("OIDN WebNN executor is disposed");if(typeof this._context.createExportableTensor!="function"||typeof this._context.exportToGPU!="function")throw this.support.reason="WebNN WebGPU tensor interop is unavailable",new Error(this.support.reason);let e=this._context.opSupportLimits?.()??{};if(this.support.fp16Conv=Ar(e,"conv2d","input","float16")&&Ar(e,"conv2d","filter","float16")&&Ar(e,"conv2d","output","float16"),!this.support.fp16Conv)throw this.support.reason="WebNN does not support FP16 conv2d",new Error(this.support.reason);let n,i;try{n=this._resources.track("ml-tensor",await this._context.createExportableTensor({dataType:"float16",shape:[4]},this._device)),i=this._resources.track("gpu-buffer",await this._context.exportToGPU(n)),this.support.gpuInterop=!0}catch(a){throw this.support.reason=`WebNN FP16 WebGPU interop failed: ${String(a)}`,new Error(this.support.reason)}finally{this._releaseBuffer(i),this._releaseTensor(n)}this.support.available=!0}catch(e){throw this._releaseContext(),e}}_constant(t,r){return t.constant({dataType:"float16",shape:[...r.desc.dims]},ea(r,this.precision))}async _createExecution(t,r){if(this._disposed)throw new Error("OIDN WebNN executor is disposed");let e=new this._builderConstructor(this._context),n=new Map,i=new Map;n.set(this._model.spec.input,e.input("input",{dataType:"float16",shape:[1,this._model.inputChannels,r,t]})),i.set(this._model.spec.input,[this._model.inputChannels,r,t]);for(let d of this._model.spec.nodes){let f,h;if(d.op==="conv2d"){let m=i.get(d.input),x=this._model.convTensors.get(d.id),b=e.conv2d(n.get(d.input),this._constant(e,x.weight),{bias:this._constant(e,x.bias),padding:[1,1,1,1],inputLayout:"nchw",filterLayout:"oihw"});f=na(e,b,d.activation),h=[x.outputChannels,m[1],m[2]]}else if(d.op==="maxPool2d"){let m=i.get(d.input);f=e.maxPool2d(n.get(d.input),{windowDimensions:[2,2],strides:[2,2],padding:[0,m[1]%2,0,m[2]%2],layout:"nchw"}),h=[m[0],Math.ceil(m[1]/2),Math.ceil(m[2]/2)]}else if(d.op==="upsample2d"){let m=i.get(d.input);f=e.resample2d(n.get(d.input),{mode:"nearest-neighbor",axes:[2,3],scales:[2,2]}),h=[m[0],m[1]*2,m[2]*2]}else{let m=d.inputs.map(x=>i.get(x));if(m.some(x=>x[1]!==m[0][1]||x[2]!==m[0][2]))throw new Error(`WebNN concat ${d.id} has mismatched spatial shapes`);f=e.concat(d.inputs.map(x=>n.get(x)),1),h=[m.reduce((x,b)=>x+b[0],0),m[0][1],m[0][2]]}n.set(d.id,f),i.set(d.id,h)}let a,u,s,l,p,c;try{return a=this._resources.track("ml-graph",await e.build({output:n.get(this._model.spec.output)})),u=this._resources.track("ml-tensor",await this._context.createExportableTensor({dataType:"float16",shape:[1,this._model.inputChannels,r,t],writable:!0},this._device)),s=this._resources.track("ml-tensor",await this._context.createExportableTensor({dataType:"float16",shape:[1,this._model.outputChannels,r,t],readable:!0},this._device)),l=this._resources.track("gpu-buffer",this._device.createBuffer({label:`oidn/webnn/output/${t}x${r}`,size:t*r*4*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})),p=this._resources.track("gpu-buffer",Si(this._device,`oidn/webnn/input/${t}x${r}`,[t,r,this._model.inputChannels])),c=this._resources.track("gpu-buffer",Si(this._device,`oidn/webnn/output/${t}x${r}`,[t,r])),{graph:a,inputTensor:u,outputTensor:s,outputBuffer:l,inputUniform:p,outputUniform:c,width:t,height:r,lastUsed:++this._clock}}catch(d){throw this._releaseBuffer(c),this._releaseBuffer(p),this._releaseBuffer(l),this._releaseTensor(s),this._releaseTensor(u),this._releaseGraph(a),d}}async _execution(t,r){let e=`${t}x${r}`,n=this._shapeCache.get(e);if(!n){let i=this._shapePromises.get(e);i||(i=(async()=>{this._pendingCreationCount++;try{return await this._createExecution(t,r)}finally{this._pendingCreationCount--}})(),this._shapePromises.set(e,i));try{if(n=await i,this._disposed)throw this._destroyExecution(n),new Error("OIDN WebNN executor is disposed");this._shapeCache.set(e,n)}finally{this._shapePromises.get(e)===i&&this._shapePromises.delete(e)}if(this._shapeCache.size>this._shapeCacheSize){let a=[...this._shapeCache.entries()].filter(([u])=>u!==e).sort((u,s)=>u[1].lastUsed-s[1].lastUsed)[0];a&&(this._shapeCache.delete(a[0]),this._retireExecution(a[1]))}}return n.lastUsed=++this._clock,n}async prewarm(t){for(let r of t)await this._execution(r.width,r.height)}async execute(t,r,e){let n=this._model.inputChannels/3;if(t.length!==n)throw new Error(`OIDN WebNN expected ${n} input buffers, got ${t.length}`);let i=await this._execution(r,e),a=this._resources.track("gpu-buffer",await this._context.exportToGPU(i.inputTensor));try{let s=t.map((d,f)=>({binding:f,resource:{buffer:d}}));s.push({binding:n,resource:{buffer:a}}),s.push({binding:n+1,resource:{buffer:i.inputUniform}});let l=this._device.createBindGroup({label:"oidn/webnn/input-bindings",layout:this._inputPipeline.getBindGroupLayout(0),entries:s}),p=this._device.createCommandEncoder({label:"oidn/webnn/input-pack"}),c=p.beginComputePass();c.setPipeline(this._inputPipeline),c.setBindGroup(0,l),c.dispatchWorkgroups(Math.ceil(r/xt),Math.ceil(e/xt),this._model.inputChannels),c.end(),this._device.queue.submit([p.finish()])}finally{this._releaseBuffer(a)}this._context.dispatch(i.graph,{input:i.inputTensor},{output:i.outputTensor});let u=this._resources.track("gpu-buffer",await this._context.exportToGPU(i.outputTensor));try{let s=this._device.createBindGroup({label:"oidn/webnn/output-bindings",layout:this._outputPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:u}},{binding:1,resource:{buffer:i.outputBuffer}},{binding:2,resource:{buffer:i.outputUniform}}]}),l=this._device.createCommandEncoder({label:"oidn/webnn/output-unpack"}),p=l.beginComputePass();p.setPipeline(this._outputPipeline),p.setBindGroup(0,s),p.dispatchWorkgroups(Math.ceil(r/xt),Math.ceil(e/xt)),p.end(),this._device.queue.submit([l.finish()])}finally{this._releaseBuffer(u)}return i.outputBuffer}async executeCPU(t,r,e){let n=await this._execution(r,e),i=r*e,a=new H(i*this._model.inputChannels);for(let l=0;l<i;l++)for(let p=0;p<this._model.inputChannels;p++)a[p*i+l]=t[l*this._model.inputChannels+p];this._context.writeTensor(n.inputTensor,a),this._context.dispatch(n.graph,{input:n.inputTensor},{output:n.outputTensor});let u=new H(await this._context.readTensor(n.outputTensor)),s=new Float32Array(i*this._model.outputChannels);for(let l=0;l<i;l++)for(let p=0;p<this._model.outputChannels;p++)s[l*this._model.outputChannels+p]=u[p*i+l];return s}_destroyExecution(t){this._releaseGraph(t.graph),this._releaseTensor(t.inputTensor),this._releaseTensor(t.outputTensor),this._releaseBuffer(t.outputBuffer),this._releaseBuffer(t.inputUniform),this._releaseBuffer(t.outputUniform)}_retireExecution(t){this._retiredExecutions.add(t),this._device.queue.onSubmittedWorkDone().catch(()=>{}).then(()=>{this._retiredExecutions.delete(t),this._destroyExecution(t)})}_releaseBuffer(t){this._resources.release("gpu-buffer",t,()=>t.destroy())}_releaseTensor(t){this._resources.release("ml-tensor",t,()=>t.destroy())}_releaseGraph(t){this._resources.release("ml-graph",t,()=>t.destroy?.())}_releaseContext(){this._resources.release("ml-context",this._context,()=>this._context.destroy?.())}getResourceInfo(){return this._resources.snapshot(this._pendingCreationCount+this._retiredExecutions.size)}dispose(){if(!this._disposed){this._disposed=!0;for(let t of this._shapeCache.values())this._destroyExecution(t);this._shapeCache.clear();for(let t of this._retiredExecutions)this._destroyExecution(t);this._retiredExecutions.clear(),this._shapePromises.clear(),this._releaseContext()}}};var aa=100;function It(o,t){return Math.ceil(o/t)*t}function Oe(o){return o.data instanceof GPUBuffer||o.data instanceof GPUTexture}var $r=class{_device;_aux;_hdr;_hdrTransfer;_dataProcessGPU;_nativeExecutor;_webNNExecutor;_modelSpec;_inputChannels;_engine;_dynamicTileController;_lastExecution;_activeExecutionFailures=new Set;_deviceLostObserved=!1;_deviceLostSettled=!1;_deviceLostReason;constructor(t,r,e={}){this._aux=e.aux||!1,this._hdr=e.hdr||!1,this._hdrTransfer=e.hdrTransfer??"pu",this._engine=e.engine??"auto";let n=e.modelSpec??fe(t),i=Ze(t,n);this._modelSpec=i.spec,this._inputChannels=i.inputChannels;let a=this._aux?9:3;if(i.inputChannels!==a)throw new Error(`OIDN model expects ${i.inputChannels} input channels, but aux=${this._aux} provides ${a}`);this._dynamicTileController=new pe(e.maxTileSize??512,e.dynamicTile),this._device=r,this._observeDeviceLoss(),this._engine==="webnn"?this._webNNExecutor=new ae(this._device,i,{precision:e.precision}):this._nativeExecutor=new ie(this._device,i,{precision:e.precision,kernel:e.kernel,gemm:e.gemm})}getDevice(){return this._device}async prepare(){if(this._webNNExecutor){await this._webNNExecutor.prepare();let t=It(this._modelSpec.receptiveField/2,16),r=[this._dynamicTileController.tileSize,this._dynamicTileController.minTileSize];await this._webNNExecutor.prewarm([...new Set(r)].map(e=>({width:e+2*t,height:e+2*t})));return}await this._nativeExecutor.prepare()}async prepareForImage(t,r,e={}){let n=It(this._modelSpec.receptiveField/2,16),i=e.tileOverlap===void 0?n:It(Math.max(0,e.tileOverlap),16),a=de(t,r,e.wholeImage?It(Math.max(t,r),16):this._dynamicTileController.tileSize,i),u=[...new Map(a.tiles.map(({input:s})=>[`${s.width}x${s.height}`,{width:s.width,height:s.height}])).values()];await this._webNNExecutor?.prewarm(u),this._nativeExecutor?.prewarm(u)}getRuntimeInfo(){return{configuredEngine:this._engine,gpuEngine:this._webNNExecutor?"webnn":"wgsl",precision:(this._webNNExecutor??this._nativeExecutor).precision,kernel:this._nativeExecutor?{configured:this._nativeExecutor.kernelSetting,gemm:this._nativeExecutor.gemm,maxSpatialInputBlocks:this._nativeExecutor.maxSpatialInputBlocks,subgroupsAvailable:this._nativeExecutor.subgroupsAvailable}:void 0,webnn:this._webNNExecutor?.support,resources:(this._webNNExecutor??this._nativeExecutor).getResourceInfo(),model:this._modelSpec.id,modelFamily:this._modelSpec.family,inputChannels:this._inputChannels,hdrTransfer:this._hdrTransfer,dynamicTile:{enabled:this._dynamicTileController.enabled,currentTileSize:this._dynamicTileController.tileSize,minTileSize:this._dynamicTileController.minTileSize,maxTileSize:this._dynamicTileController.maxTileSize,targetTileTimeMs:this._dynamicTileController.targetTileTimeMs},lastExecution:this._lastExecution,activeExecutionCount:this._activeExecutionFailures.size}}_observeDeviceLoss(){if(this._activeExecutionFailures??=new Set,this._deviceLostObserved)return;this._deviceLostObserved=!0;let t=this._device.lost;if(!t)return;let r=e=>{if(this._deviceLostSettled)return;this._deviceLostSettled=!0,this._deviceLostReason=e;let n=[...this._activeExecutionFailures];this._activeExecutionFailures.clear();for(let i of n)i(e)};t.then(e=>r(new Error(`WebGPU device lost: ${e.message}`)),r)}_registerExecutionFailure(t){return this._observeDeviceLoss(),this._activeExecutionFailures.add(t),this._deviceLostSettled&&(this._activeExecutionFailures.delete(t),queueMicrotask(()=>t(this._deviceLostReason))),()=>this._activeExecutionFailures.delete(t)}profileNextExecution(){return this._nativeExecutor?.profileNextExecution()??!1}getLastExecutionProfile(){return this._nativeExecutor?.getLastExecutionProfile()}_processImageData(t,r,e,n){let i=t.data,a=i.length/4,u=this._aux?9:3,s=new Float32Array(a*u);if(r&&!e||e&&!r)throw new Error("Normal map and albedo map are both required");if(r&&e&&(r.width!==e.width||r.height!==e.height||t.width!==r.width||t.height!==r.height))throw new Error("Image size mismatch");let l=r?.data,p=e?.data;for(let c=0;c<i.length;c+=4){let d=c/4*u;for(let f=0;f<3;f++)n?s[d+f]=i[c+f]:s[d+f]=i[c+f]/255,l&&(s[d+f+3]=l[c+f]/255),p&&(s[d+f+6]=p[c+f]/255)}return s}_readTile(t,r,e,n){let i=new Float32Array(e.width*e.height*r),a=t.length/(n*r);for(let u=0;u<e.height;u++)for(let s=0;s<e.width;s++){let l=Math.min(n-1,s+e.x),c=(Math.min(a-1,u+e.y)*n+l)*r,d=(u*e.width+s)*r;for(let f=0;f<r;f++)i[d+f]=t[c+f]}return i}_writeTile(t,r,e,n,i,a){let{data:u,width:s}=t,l=e.x-r.x,p=e.y-r.y;for(let c=0;c<e.height;c++)for(let d=0;d<e.width;d++){let f=((c+p)*i+d+l)*3,h=((c+e.y)*s+(d+e.x))*4;for(let m=0;m<3;m++)a?u[h+m]=n[f+m]:u[h+m]=Math.min(Math.max(n[f+m]*255,0),255);t.data[h+3]=a?1:255}}async _executeTile(t,r,e,n,i,a,u,s,l){let p=this._aux?9:3,c=new Pt(n.input.x,n.input.y,n.input.width,n.input.height),d=new Pt(n.output.x,n.output.y,n.output.width,n.output.height),f=c.width,h=c.height,m,x,b=1,g=this._device,y=this._dataProcessGPU;if(t instanceof Float32Array){let v=this._readTile(t,p,c,a);s&&(b=ao({data:v,channels:p}),v=He({data:v,channels:p,inputScale:b,transfer:this._hdrTransfer})),x=await(this._webNNExecutor??this._nativeExecutor).executeCPU(v,f,h)}else{y||(y=this._dataProcessGPU=new ue(g,s,this._hdrTransfer)),y.setImageSize(a,u),y.setInputTile(c),i&&y.copyInputDataToOutput(t.color);let{color:v,albedo:P,normal:I}=y.forward(t.color,this._aux?t.albedo:void 0,this._aux?t.normal:void 0,l);m=await(this._webNNExecutor??this._nativeExecutor).execute(this._aux?[v,P,I]:[v],f,h)}let E;if(t instanceof Float32Array){s&&(x=je({data:x,channels:3,inputScale:b,transfer:this._hdrTransfer})),this._writeTile(e,c,d,x,c.width,s);for(let v=0;v<d.height;v++)for(let P=0;P<d.width;P++){let I=(v*d.width+P)*4,$=((v+d.y)*a+(P+d.x))*4;for(let k=0;k<4;k++)r.data[I+k]=e.data[$+k]}}else y.setOutputTile(d,c),E=y.inverse(m,t.color);return E}tileExecute({color:t,albedo:r,normal:e,done:n,progress:i,denoiseAlpha:a,tileOverlap:u,wholeImage:s,scheduling:l="event-loop",error:p}){if(this._aux&&(!r||!e))throw new Error("Normal map and albedo map are both required");if(!this._aux&&(r||e))throw new Error("Normal map and albedo map are not required");let c=t.width,d=t.height,f=this._dynamicTileController.tileSize,h=s?It(Math.max(c,d),16):f,m=It(this._modelSpec.receptiveField/2,16),x=u===void 0?m:It(Math.max(0,u),16),b=de(c,d,h,x),g=b.tiles.length>1,y=this._hdr||!1,E;Oe(t)||(E=this._processImageData(t,r,e,y));function v(X,Y){return y?{data:new Float32Array(X*Y*4),width:X,height:Y}:new ImageData(X,Y)}let P=Oe(t)?void 0:v(c,d),I="active",$,k,C=()=>!1,R=()=>typeof performance>"u"?Date.now():performance.now(),$t=R(),W=[],K=()=>{$!==void 0&&(clearTimeout($),$=void 0),k!==void 0&&typeof cancelAnimationFrame<"u"&&(cancelAnimationFrame(k),k=void 0)},Xt=X=>{console.error("OIDN error callback failed",X)},Fe=X=>{if(I==="active")if(I="settled",K(),C(),p)try{Promise.resolve(p(X)).catch(Xt)}catch(Y){Xt(Y)}else console.error("OIDN execution failed",X)},Qi=X=>{if(l==="event-loop"||typeof requestAnimationFrame>"u")$=setTimeout(()=>{$=void 0,X()},0);else{let Y=()=>{K(),X()};k=requestAnimationFrame(Y),$=setTimeout(Y,aa)}},Cr=async X=>{if(I!=="active")return;let Y=b.tiles[X],Nr=Oe(t)?void 0:v(Y.output.width,Y.output.height),tn=R(),en=await this._executeTile(Oe(t)?{color:t.data,albedo:r?.data,normal:e?.data}:E,Nr,P,Y,X===0,c,d,y,a);if(I!=="active")return;let Or=P||{data:en,width:c,height:d};if(i&&await i(Or,Nr,new Pt(Y.output.x,Y.output.y,Y.output.width,Y.output.height),X,b.tiles.length),I!=="active")return;let rn=X+1<b.tiles.length;if(await this._device.queue.onSubmittedWorkDone(),I!=="active")return;await(async()=>{if(W.push(R()-tn),I==="active")if(rn)Qi(()=>{I==="active"&&Cr(X+1).catch(Fe)});else{let ot=[...W].sort((We,Xe)=>We-Xe),Ge=Math.floor(ot.length/2),on=ot.length%2?ot[Ge]:(ot[Ge-1]+ot[Ge])/2;this._lastExecution={width:c,height:d,tileCount:b.tiles.length,tileColumns:b.columns,tileRows:b.rows,tileOverlap:b.overlap,inputPixelCount:b.inputPixelCount,inputShapeCount:b.inputShapeCount,durationMs:R()-$t,tileTimeMs:{min:ot[0],median:on,mean:ot.reduce((We,Xe)=>We+Xe,0)/ot.length,max:ot[ot.length-1]}},g&&this._dynamicTileController.observe(W),C(),await n(Or),I==="active"&&(I="settled")}})()};return C=this._registerExecutionFailure(Fe),Cr(0).catch(Fe),()=>{I==="active"&&(I="aborted",K(),C())}}dispose(){this._dataProcessGPU?.dispose(),this._nativeExecutor?.dispose(),this._webNNExecutor?.dispose()}},Mi=$r;async function Ci(){if(!navigator.gpu)throw new Error("WebGPU is not available");let o={powerPreference:"high-performance"},t=await navigator.gpu.requestAdapter(o);if(!t)throw new Error("No WebGPU adapter is available");let r={},e=[];t.features.has("timestamp-query")&&e.push("timestamp-query"),t.features.has("bgra8unorm-storage")&&e.push("bgra8unorm-storage"),t.features.has("shader-f16")&&e.push("shader-f16"),r.requiredFeatures=e;let n=t.limits;return r.requiredLimits={maxComputeWorkgroupStorageSize:n.maxComputeWorkgroupStorageSize,maxComputeWorkgroupsPerDimension:n.maxComputeWorkgroupsPerDimension,maxStorageBufferBindingSize:n.maxStorageBufferBindingSize,maxBufferSize:n.maxBufferSize,maxComputeWorkgroupSizeX:n.maxComputeWorkgroupSizeX,maxComputeInvocationsPerWorkgroup:n.maxComputeInvocationsPerWorkgroup},t.requestDevice(r)}async function sa(o,t,r){let e=t?.device??await Ci(),n=zr(o),i=new Mi(n,e,r);return await i.prepare(),i}async function Ni(o,t,r){return fetch(o).then(e=>e.arrayBuffer()).then(e=>sa(e,t,r))}var ua={a:2.43,b:.1,c:2.36,d:.62,e:.16},{a:Oi,b:zi,c:Ri,d:Li,e:Ui}=ua;var ze=`
vec3 curve(vec3 x) { x = max(x, vec3(0.)); return clamp((x * (${Oi.toFixed(4)} * x + ${zi.toFixed(4)})) / (x * (${Ri.toFixed(4)} * x + ${Li.toFixed(4)}) + ${Ui.toFixed(4)}), 0., 1.); }
vec3 uncurve(vec3 y) { y = min(y, vec3(.96)); vec3 A = ${Oi.toFixed(4)} - y * ${Ri.toFixed(4)}, B = ${zi.toFixed(4)} - y * ${Li.toFixed(4)}, C = -y * ${Ui.toFixed(4)}; return (-B + sqrt(max(vec3(0.), B * B - 4. * A * C))) / (2. * A); }
vec3 toSRGB(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(1e-5)), vec3(1. / 2.4)) - .055, step(.0031308, c)); }
`;var Di=5;var{PI:Ns,max:Os,min:zs,abs:Rs,sqrt:Ls,floor:Us,ceil:Ds,sin:Fs,cos:Gs}=Math;var Fi=`#version 300 es
void main() { vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.); gl_Position = vec4(p, 0., 1.); }`,Gi=`#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp sampler2DArray; precision highp sampler3D;
layout(location = 0) out vec4 oC; layout(location = 1) out vec4 oA; layout(location = 2) out vec4 oN;
uniform sampler2D tNode, tTri, tAttr, tMat, tInfo, tLight; uniform sampler3D tProbe; uniform sampler2DArray tC, tN, tOutA, tOutB;
uniform vec3 uPos, uR, uU, uF, uSunDir, uSun, uExposure, uProbeSize; uniform vec2 uTan, uSize; uniform int uSample, uWins, uLamps, uBounces; uniform float uLight, uMix, uGain, uTexSize, uClamp;
#define PI 3.14159265
${ze}
uvec4 seed;
float rnd() { seed = seed * 1664525u + 1013904223u; seed.x += seed.y * seed.w; seed.y += seed.z * seed.x; seed.z += seed.x * seed.y; seed.w += seed.y * seed.z; seed ^= seed >> 16u; seed.x += seed.y * seed.w; return float(seed.x >> 8u) / 16777216.; }
vec4 at(sampler2D t, int i) { return texelFetch(t, ivec2(i & 2047, i >> 11), 0); }
float lum(vec3 c) { return dot(c, vec3(.2126, .7152, .0722)); }

// ---- what a ray meets
float hT, hU, hV, thru; int hI; bool hBack;
void box(int n, vec3 o, vec3 inv, out float t0, out float t1, out vec4 a, out vec4 b) { a = at(tNode, n * 2); b = at(tNode, n * 2 + 1); vec3 p = (a.xyz - o) * inv, q = (b.xyz - o) * inv, lo = min(p, q), hi = max(p, q); t0 = max(max(lo.x, lo.y), max(lo.z, 0.)); t1 = min(min(hi.x, hi.y), min(hi.z, hT)); }
void trace(vec3 o, vec3 d, float far, bool any) {
  vec3 inv = 1. / (d + vec3(lessThan(abs(d), vec3(1e-7))) * 1e-7); int st[40]; int sp = 0; hI = -1; hT = far; thru = 1.; int first = 0, count = 0, node = 0; { vec4 a = at(tNode, 0), b = at(tNode, 1); node = int(a.w); count = int(b.w); }
  for (int k = 0; k < 900; k++) {
    if (count > 0) {
      for (int i = node; i < node + count; i++) {
        vec4 A = at(tTri, i * 3), B = at(tTri, i * 3 + 1), C = at(tTri, i * 3 + 2); vec3 p = cross(d, C.xyz); float det = dot(B.xyz, p); if (abs(det) < 1e-11) continue; float inv2 = 1. / det; vec3 s = o - A.xyz; float u = dot(s, p) * inv2; if (u < 0. || u > 1.) continue; vec3 q = cross(s, B.xyz); float v = dot(d, q) * inv2; if (v < 0. || u + v > 1.) continue; float t = dot(C.xyz, q) * inv2;
        if (t > 1e-4 && t < hT) { if (any) { if (B.w > 0.) { thru *= B.w; continue; } thru = 0.; hI = i; return; } hT = t; hU = u; hV = v; hI = i; hBack = det < 0.; }
      }
    } else {
      float a0, a1, b0, b1; vec4 la, lb, ra, rb; box(node, o, inv, a0, a1, la, lb); box(node + 1, o, inv, b0, b1, ra, rb); bool l = a0 <= a1, r = b0 <= b1;
      if (l && r) { bool near = a0 <= b0; if (sp < 40) st[sp++] = near ? node + 1 : node; vec4 A = near ? la : ra, B = near ? lb : rb; node = int(A.w); count = int(B.w); continue; }
      if (l) { node = int(la.w); count = int(lb.w); continue; } if (r) { node = int(ra.w); count = int(rb.w); continue; }
    }
    // (what waits is looked at again: something nearer may have been found since)
    bool found = false; while (sp > 0) { int n = st[--sp]; float t0, t1; vec4 a, b; box(n, o, inv, t0, t1, a, b); if (t0 <= t1) { node = int(a.w); count = int(b.w); found = true; break; } } if (!found) return;
  }
}

// ---- the outside: the picture of what is really there
vec3 plate(vec3 d, float lod) {
  vec3 a = abs(d); float f, u, v; if (a.x >= a.y && a.x >= a.z) { f = d.x > 0. ? 0. : 2.; u = (d.x > 0. ? d.z : -d.z) / a.x; v = d.y / a.x; } else if (a.z >= a.y) { f = d.z > 0. ? 1. : 3.; u = (d.z > 0. ? -d.x : d.x) / a.z; v = d.y / a.z; } else { f = d.y > 0. ? 4. : 5.; u = d.z / a.y; v = (d.y > 0. ? -d.x : d.x) / a.y; }
  vec3 q = vec3(u * .5 + .5, .5 - v * .5, f); return mix(textureLod(tOutA, q, lod).rgb, textureLod(tOutB, q, lod).rgb, uMix);
}
vec3 probe(vec3 P, vec3 N, vec3 G, int room) {
  vec4 r0 = texelFetch(tInfo, ivec2(0, room), 0), r1 = texelFetch(tInfo, ivec2(1, room), 0), r2 = texelFetch(tInfo, ivec2(2, room), 0); vec3 g = clamp((P + G * .12 - r0.xyz) * r1.xyz, vec3(0.), r2.xyz - 1.), w = N * N;
#define LK(d) textureLod(tProbe, vec3((g.x + .5) / uProbeSize.x, (g.y + .5 + (d) * ${Di}.) / uProbeSize.y, (g.z + .5 + r0.w) / uProbeSize.z), 0.).rgb
  return LK(N.x > 0. ? 0. : 1.) * w.x + LK(N.y > 0. ? 2. : 3.) * w.y + LK(N.z > 0. ? 4. : 5.) * w.z;
}
void frame(vec3 n, out vec3 a, out vec3 b) { float s = n.z >= 0. ? 1. : -1., p = -1. / (s + n.z), q = n.x * n.y * p; a = vec3(1. + s * n.x * n.x * p, s * q, -s * n.x); b = vec3(q, s + n.y * n.y * p, -n.y); }

// ---- the surface a path stands on
vec3 P, N, G, V, alb, f0; float ro_, a2, metal, pSpec, through; int room;
float ggxD(float nh) { float d = nh * nh * (a2 - 1.) + 1.; return a2 / (PI * d * d); }
float lam(float c) { return 2. / (1. + sqrt(1. + a2 * (1. - c * c) / (c * c))); }
/** What the surface sends on towards V of light from L, times the cosine; and how likely the next ray would go there. */
vec3 bsdf(vec3 L, out float pdf) {
  float nl = dot(N, L), nv = max(dot(N, V), .02); pdf = 0.; if (dot(G, L) <= 0. || nl <= 0.) { if (through > 0. && dot(G, L) < 0.) { pdf = (1. - pSpec) * through * abs(nl) / PI; return alb * (1. - metal) * through * abs(nl) / PI; } return vec3(0.); }
  vec3 H = normalize(L + V); float nh = max(dot(N, H), 0.), vh = max(dot(V, H), 0.), D = ggxD(nh), Gv = lam(nv), Gl = lam(max(nl, .001)); vec3 F = f0 + (1. - f0) * pow(1. - vh, 5.); vec3 s = F * (D * Gv * Gl / (4. * nv)); pdf = pSpec * D * Gv / (4. * nv) + (1. - pSpec) * (1. - through) * nl / PI;
  return s + (1. - F) * (1. - metal) * alb * (1. - through) * nl / PI;
}
vec3 bounce() {
  vec3 T, B; frame(N, T, B); float r1 = rnd(), r2 = rnd(); if (rnd() < pSpec) { // a facet that can be seen from V
    vec3 v = vec3(dot(V, T), dot(V, B), max(dot(V, N), .02)); float a = sqrt(a2); vec3 vh = normalize(vec3(a * v.xy, v.z)); float l2 = dot(vh.xy, vh.xy); vec3 t1 = l2 > 0. ? vec3(-vh.y, vh.x, 0.) / sqrt(l2) : vec3(1., 0., 0.), t2 = cross(vh, t1); float r = sqrt(r1), ph = 2. * PI * r2, x = r * cos(ph), y = r * sin(ph), s = .5 * (1. + vh.z); y = (1. - s) * sqrt(max(0., 1. - x * x)) + s * y; vec3 h = x * t1 + y * t2 + sqrt(max(0., 1. - x * x - y * y)) * vh; h = normalize(vec3(a * h.xy, max(0., h.z))); return reflect(-V, normalize(T * h.x + B * h.y + N * h.z)); }
  float r = sqrt(r1), ph = 2. * PI * r2; vec3 d = T * (r * cos(ph)) + B * (r * sin(ph)) + N * sqrt(max(0., 1. - r1)); if (through > 0. && rnd() < through) d -= 2. * dot(d, N) * N; return normalize(d);
}

// ---- windows and lamps: how much each is likely to give here
float windowShare(int i, vec3 p, vec3 n, int rm, out vec4 a, out vec4 b, out vec4 c) { a = at(tLight, i * 3); b = at(tLight, i * 3 + 1); c = at(tLight, i * 3 + 2); bool x = a.x < .5; float s = ((x ? p.x : p.z) - a.y) * -a.z; if (s < .02) return 0.; float m = clamp(x ? p.z : p.x, b.x, b.y), h = clamp(p.y, b.z, b.w); vec3 q = (x ? vec3(a.y, h, m) : vec3(m, h, a.y)) - p, qm = (x ? vec3(a.y, (b.z + b.w) * .5, (b.x + b.y) * .5) : vec3((b.x + b.y) * .5, (b.z + b.w) * .5, a.y)) - p; float d2 = dot(q, q), area = (b.y - b.x) * (b.w - b.z), dm = dot(qm, qm); float w = c.x * min(area * s / (sqrt(dm) * max(dm, .4)), 3.) * (.12 + max(0., dot(n, normalize(q)))); return w * (int(a.w + .5) == rm ? 1. : .05); }
float windowPdf(vec3 p, vec3 n, vec3 d, int rm, float total) { // how likely the choice above would have sent a ray this way
  for (int i = 0; i < uWins; i++) { vec4 a, b, c; float w = windowShare(i, p, n, rm, a, b, c); if (w <= 0.) continue; bool x = a.x < .5; float dn = x ? d.x : d.z; if (dn * a.z <= 1e-4) continue; float t = (a.y - (x ? p.x : p.z)) / dn, s = x ? p.z + d.z * t : p.x + d.x * t, h = p.y + d.y * t; if (s > b.x && s < b.y && h > b.z && h < b.w) return w / total * t * t / (abs(dn) * (b.y - b.x) * (b.w - b.z)); } return 0.; }
bool sunComesIn(vec3 p) { for (int i = 0; i < uWins; i++) { vec4 a = at(tLight, i * 3), b = at(tLight, i * 3 + 1); bool x = a.x < .5; float dn = x ? uSunDir.x : uSunDir.z; if (dn * a.z <= 1e-4) continue; float t = (a.y - (x ? p.x : p.z)) / dn; if (t < -.4) continue; float s = x ? p.z + uSunDir.z * t : p.x + uSunDir.x * t, h = p.y + uSunDir.y * t; if (s > b.x - .06 && s < b.y + .06 && h > b.z - .06 && h < b.w + .06) return true; } return false; }

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy); seed = uvec4(px, uint(uSample), 7u); rnd(); rnd();
  // (a soft round spot for every pixel, so that edges come out as a lens draws them. Within one sample the ray is moved aside alike for all pixels: by chance for each, the pixels along an edge would differ, and the network would take that for a pattern)
  vec2 jk = fract(float(uSample) * vec2(.7548776662, .5698402910) + .5); float jr = sqrt(jk.x) * .75, ja = jk.y * 6.2831853; vec2 s = (vec2(px) + .5 + jr * vec2(cos(ja), sin(ja))) / uSize * 2. - 1.; vec3 o = uPos, d = normalize(uF + uR * (s.x * uTan.x) + uU * (s.y * uTan.y)); float cone = uTan.y * 2. / uSize.y;
  vec3 L = vec3(0.), T = vec3(1.), aA = vec3(0.), aN = vec3(0.), sunC = vec3(0.), sunD = vec3(0.), liC = vec3(0.), liD = vec3(0.), nextD = vec3(0.), nextT = vec3(1.), from = vec3(0.), prevN = vec3(0.); float liFar = 0., pdfB = 0., far = 200., path = 0., total = 0., liftSun = 1.; int state = 0, depth = 0, prevRoom = 0; int panes = 0; bool aux = false, blind = false, veil = false, seen = true, straight = true, outside = false; float limit = 1e9;
  for (int i = 0; i < 26; i++) {
    trace(o, d, far, state != 0);
    if (state == 1) { L += min(T * sunC * thru, vec3(limit)); if (liC.x + liC.y + liC.z > 0.) { state = 2; d = liD; far = liFar; o = from + G * (dot(G, d) > 0. ? .002 : -.002); continue; } state = 3; }
    else if (state == 2) { L += min(T * liC * thru, vec3(limit)); state = 3; }
    if (state == 3) { if (depth > uBounces) break; T *= nextT; if (max(T.x, max(T.y, T.z)) < .004) break; d = nextD; o = from + G * (dot(G, d) > 0. ? .002 : -.002); far = 200.; state = 0; continue; }

    if (hI < 0) { // out of the flat
      vec3 c = plate(d, straight ? 0. : 3.5); if (straight) { vec3 e = uncurve(min(c * uGain, vec3(.955))) / uExposure; L += T * e; if (!aux) { aA = min(c, vec3(1.)); aN = vec3(0.); aux = true; } } else { float w = 1.; if (!seen && !outside) { float q = windowPdf(from, prevN, d, prevRoom, total); w = pdfB / (pdfB + q); } if (veil) c = mix(c, vec3(lum(c)), .65); L += min(T * c * uLight * w, vec3(limit)); } break;
    }
    int id = hI; vec4 A = at(tTri, id * 3), B = at(tTri, id * 3 + 1), C = at(tTri, id * 3 + 2); int row = int(A.w + .5); vec4 c0 = texelFetch(tMat, ivec2(0, row), 0), c1 = texelFetch(tMat, ivec2(1, row), 0), c2 = texelFetch(tMat, ivec2(2, row), 0), c3 = texelFetch(tMat, ivec2(3, row), 0), c4 = texelFetch(tMat, ivec2(4, row), 0);
    vec3 hit = o + d * hT; path += hT; V = -d; G = normalize(cross(B.xyz, C.xyz)); if (dot(G, V) < 0.) G = -G;
    if (c4.x > 1.5) { // a pane: some of it mirrors, the rest goes straight on (a pane has two faces: only the one met first mirrors)
      if (!hBack) {
        float F = min(.95, (.04 + .96 * pow(1. - max(dot(G, V), 0.), 5.)) * 1.8 + .01), p = F; bool r; if (straight && depth == 0 && panes++ == 0) { p = .25; r = (uSample & 3) == 0; } else r = rnd() < F; // (of what the eye sees first, every fourth look goes to the mirror image: even, so that it is calm)
        T *= r ? F / p : (1. - F) / (1. - p); if (r) { d = reflect(d, G); if (straight) blind = true; straight = false; seen = true; }
      } o = hit + d * .0015; continue; }
    vec4 n0 = at(tAttr, id * 4), n1 = at(tAttr, id * 4 + 1), n2 = at(tAttr, id * 4 + 2), u3 = at(tAttr, id * 4 + 3); float w0 = 1. - hU - hV; N = normalize(n0.xyz * w0 + n1.xyz * hU + n2.xyz * hV); vec2 q0 = vec2(n0.w, n1.w), q1 = vec2(n2.w, u3.x), q2 = u3.yz, st = (q0 * w0 + q1 * hU + q2 * hV) * c1.y; if (dot(N, G) < 0.) N = -N; if (dot(N, V) < 0.) N = normalize(N - 1.02 * dot(N, V) * V);
    if (c4.x > .5) { float open = mix(.45, .05, pow(1. - abs(dot(N, V)), 1.6)); if (!aux) { aux = true; aA = c0.rgb; aN = N; } if (rnd() < open) { o = hit + d * .0015; continue; } } // (the gaps of a thin weave)
    room = int(c3.w + .5); alb = c0.rgb; ro_ = c0.a; metal = c1.x; through = c1.w;
    if (c4.y >= 0.) {
      float lod = log2(max(1., cone * path / max(.15, abs(dot(G, V))) * c1.y * uTexSize)) + (depth > 0 ? 2. : 0.); vec3 k = textureLod(tC, vec3(st, c4.y), lod).rgb, nt = textureLod(tN, vec3(st, c4.y), lod).rgb; alb *= k / c3.rgb; ro_ *= nt.b * 2.;
      if (depth == 0) { vec2 d1 = (q1 - q0), d2 = (q2 - q0); float det = d1.x * d2.y - d2.x * d1.y; if (abs(det) > 1e-12) { vec3 Tn = (B.xyz * d2.y - C.xyz * d1.y) / det, Bn = (C.xyz * d1.x - B.xyz * d2.x) / det; Tn = normalize(Tn - N * dot(Tn, N)); Bn = normalize(Bn - N * dot(Bn, N)); vec2 e = (nt.xy * 2. - 1.) * c2.a; vec3 M = normalize(N * sqrt(max(.05, 1. - dot(e, e))) + Tn * e.x + Bn * e.y); if (dot(M, V) > .01) N = M; } }
    }
    alb = min(alb, vec3(.92)); float nv = max(dot(N, V), .02); alb = min(alb * (1. + c1.z * 1.1 * pow(1. - nv, 3.5)), vec3(.95)); ro_ = clamp(ro_, .03, 1.); a2 = pow(ro_, 4.); f0 = mix(vec3(.04), alb, metal); vec3 Fv = f0 + (1. - f0) * pow(1. - nv, 5.) * (1. - ro_ * .7); { float a = lum(Fv), b = lum(alb) * (1. - metal); pSpec = clamp(a / (a + b + 1e-4), .08, metal > .5 ? 1. : .92); }
    if (c4.z > .5 || seen) L += min(T * c2.rgb * (seen ? nv * .45 + .55 : 0.), vec3(seen ? 1e9 : limit));
    if (!aux && !(metal > .5 && ro_ < .12)) { aux = true; aA = straight ? alb * (1. - metal) + f0 * metal : alb * .9; aN = N; if (c2.r + c2.g > .02) aA = vec3(1.); }
    veil = c4.x > .5; P = hit; from = hit; outside = room == 9; prevN = N; prevRoom = room == 1 ? 0 : room; bool mirror = ro_ < .12 && metal > .5;
    if (depth >= uBounces) { L += min(T * (alb * (1. - metal) + f0 * .6) / PI * probe(P, N, G, room), vec3(limit)); break; }

    // the sun
    sunC = vec3(0.); float pb; if (uSun.x > .001 && !mirror && (outside || sunComesIn(P))) { float z = 1. - rnd() * .0000212, r = sqrt(max(0., 1. - z * z)), a = rnd() * 6.2831853; vec3 t, b; frame(uSunDir, t, b); sunD = normalize(uSunDir * z + (t * cos(a) + b * sin(a)) * r); sunC = bsdf(sunD, pb) * uSun; }
    // one window or lamp, picked by its share
    liC = vec3(0.); total = 0.; if (!mirror) {
      int pick = -1; float share = 0.; vec4 pa, pb2, pc; if (!outside) for (int j = 0; j < uWins; j++) { vec4 a, b, c; float w = windowShare(j, P, N, prevRoom, a, b, c); if (w > 0.) { total += w; if (rnd() * total < w) { pick = j; share = w; pa = a; pb2 = b; pc = c; } } }
      for (int j = 0; j < uLamps; j++) { vec4 a = at(tLight, 192 + j * 2), b = at(tLight, 193 + j * 2); vec3 q = a.xyz - P; float d2 = max(dot(q, q), .03), l = sqrt(d2), w = lum(b.rgb) / d2 * (.06 + max(0., dot(N, q / l))) * (b.w > 0. ? pow(max(q.y / l, 0.), b.w) + .01 : 1.); int g = int(floor(a.w)); w *= g == prevRoom ? 1. : .02; if (w > 0.) { total += w; if (rnd() * total < w) { pick = 1000 + j; share = w; pa = a; pb2 = b; } } }
      if (pick >= 1000) { float rr = fract(pa.w) * 2.; vec3 j = vec3(rnd(), rnd(), rnd()) * 2. - 1.; vec3 q = pa.xyz + normalize(j + 1e-4) * rr * .8 - P; float d2 = dot(q, q), l = sqrt(d2); liD = q / l; liFar = l - .02; liC = min(bsdf(liD, pb), vec3(24.)) * pb2.rgb * (pb2.w > 0. ? pow(max(liD.y, 0.), pb2.w) : 1.) / max(d2, .02) * (total / share); }
      else if (pick >= 0) { bool x = pa.x < .5; float m = mix(pb2.x, pb2.y, rnd()), h = mix(pb2.z, pb2.w, rnd()); vec3 q = (x ? vec3(pa.y, h, m) : vec3(m, h, pa.y)) - P; float d2 = dot(q, q), l = sqrt(d2); liD = q / l; float c = abs(x ? liD.x : liD.z), pw = share / total * d2 / (max(c, 1e-3) * (pb2.y - pb2.x) * (pb2.w - pb2.z)); liFar = 200.; vec3 f = bsdf(liD, pb); vec3 sky = plate(liD, 3.5); if (c4.x > .5) sky = mix(sky, vec3(lum(sky)), .65); liC = f * sky * uLight / max(pw, 1e-5) * (pw / (pw + pb)); }
    }
    // where the path goes on
    nextD = bounce(); { float p2; vec3 f = bsdf(nextD, p2); pdfB = p2; nextT = p2 > 1e-6 ? f / p2 : vec3(0.); if (mirror) { nextT = f0; } } seen = mirror || (ro_ < .22 && dot(nextD, reflect(-V, N)) > .985); straight = false; if (mirror) { seen = true; }
    depth++; if (depth > 0) limit = uClamp; bool sunny = sunC.x + sunC.y + sunC.z > 0., lit = liC.x + liC.y + liC.z > 0.;
    if (sunny) { state = 1; d = sunD; far = 200.; } else if (lit) { state = 2; d = liD; far = liFar; } else { state = 0; T *= nextT; if (max(T.x, max(T.y, T.z)) < .004) break; d = nextD; far = 200.; }
    o = from + G * (dot(G, d) > 0. ? .002 : -.002);
  }
  if (any(isnan(L)) || any(isinf(L))) L = vec3(0.);
  oC = vec4(min(L * uExposure, vec3(60.)), 1.); float w = blind ? 0. : panes > 0 ? 1.3333333 : 1.; oA = vec4(aA, 1.) * w; oN = vec4(aN, 1.) * w; // (what a pane mirrors says nothing about what stands behind it)
}`,Wi=`#version 300 es
precision highp float; uniform sampler2D tLight, tGlow; uniform vec2 uSize; uniform float uGlow; out vec4 o;
${ze}
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(.06711056, .00583715)))); }
void main() { vec2 p = vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y) / uSize; vec3 c = curve(texelFetch(tLight, ivec2(gl_FragCoord.xy), 0).rgb), g = vec3(0.); vec2 q = gl_FragCoord.xy / uSize; for (int l = 3; l < 7; l++) { vec2 e = exp2(float(l)) / uSize * .5; g += (textureLod(tGlow, q + e, float(l)).rgb + textureLod(tGlow, q - e, float(l)).rgb + textureLod(tGlow, q + vec2(e.x, -e.y), float(l)).rgb + textureLod(tGlow, q + vec2(-e.x, e.y), float(l)).rgb) * .25 * .55; }
  c = min(c + g * uGlow * (1. - .8 * c), 1.); o = vec4(toSRGB(c) + (ign(gl_FragCoord.xy) - .5) / 255., 1.); }`,Xi=`#version 300 es
precision highp float; uniform sampler2D tLight; out vec4 o; ${ze}
void main() { vec3 c = curve(texelFetch(tLight, ivec2(gl_FragCoord.xy), 0).rgb); o = vec4(c * smoothstep(.78, 1., dot(c, vec3(.2126, .7152, .0722))), 1.); }`,Yi=`#version 300 es
precision highp float; uniform sampler2D tIn, tA, tN; uniform float uStep, uSharp; uniform int uFirst, uLast; out vec4 o;
void main() { ivec2 p = ivec2(gl_FragCoord.xy), m = textureSize(tIn, 0) - 1; vec4 a0 = texelFetch(tA, p, 0), n0 = texelFetch(tN, p, 0); vec3 al = a0.rgb / max(a0.a, .001), nn = n0.rgb / max(n0.a, .001); vec4 c0 = texelFetch(tIn, p, 0); vec3 k0 = uFirst == 1 ? c0.rgb / c0.a / (al + .02) : c0.rgb, s = vec3(0.); float w = 0., l0 = dot(k0, vec3(.333)); float K[3] = float[3](.375, .25, .0625);
  for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { ivec2 q = clamp(p + ivec2(i, j) * int(uStep), ivec2(0), m); vec4 a1 = texelFetch(tA, q, 0), n1 = texelFetch(tN, q, 0), c = texelFetch(tIn, q, 0); vec3 a = a1.rgb / max(a1.a, .001), k = uFirst == 1 ? c.rgb / c.a / (a + .02) : c.rgb; float l = dot(k, vec3(.333)), e = K[abs(i)] * K[abs(j)] * exp(-dot(a - al, a - al) * 60.) * exp(-dot(n1.rgb / max(n1.a, .001) - nn, n1.rgb / max(n1.a, .001) - nn) * 14.) * exp(-abs(l - l0) / (uSharp * (sqrt(max(l0, .0)) + .06))); s += k * e; w += e; }
  s /= max(w, 1e-5); o = vec4(uLast == 1 ? s * (al + .02) : s, 1.); }`;var qi=Math.PI/180,{sin:Vs,cos:Hs,exp:js,max:ca,min:la,pow:Pr,asin:Ks,sqrt:Zs}=Math,Js=51.5*qi,Qs=11.1*qi;var Vi=o=>o[0]*.2126+o[1]*.7152+o[2]*.0722;function Sr(o){let t=o/100,r=[t<=66?255:329.7*Pr(t-60,-.1332),t<=66?99.47*Math.log(t)-161.12:288.12*Pr(t-60,-.0755),t>=66?255:t<=19?0:138.52*Math.log(t-10)-305.04].map(n=>Pr(ca(0,la(255,n))/255,2.2)),e=Vi(r);return r.map(n=>n/e)}var pa={planks:1,boucle:.9,linen:.8,weave:.9,velvet:.5,pile:.8,berber:.9,leather:.8,plaster:.5,limewash:.7,facade:.8};function Hi(o,t){let r=o.tex&&t&&t[o.tex],e=r&&r.own,n=r?r.mean:[1,1,1],i=o.glow?Sr(2900).map((a,u)=>a*o.glow*.35*(.4+.6*o.color[u])):[0,0,0];return[...e?n:o.color,o.rough,o.metal,1/(e&&o.tex.startsWith("art")?1:o.tile||1),o.sheen,o.sheer||(o.thin?.3:o.lampPart?.4:0),...i,pa[o.tex]??.7,...n]}var da={n:[[1,0,0],[0,0,1],[0,1,0]],e:[[0,0,1],[-1,0,0],[0,1,0]],s:[[-1,0,0],[0,0,-1],[0,1,0]],w:[[0,0,-1],[1,0,0],[0,1,0]],u:[[0,1,0],[0,0,1],[-1,0,0]],d:[[0,-1,0],[0,0,1],[1,0,0]]},ji=Object.keys(da);var w=(o,t,r,e,n,i,a,u,s={})=>({id:o,use:[].concat(t),tr:r,en:e,tex:n,tile:i,color:a,rough:u,metal:0,words:[],...s}),fa=[w("floor-oak","floor","Do\u011Fal me\u015Fe parke","natural oak boards","planks",2.4,"#c9a47a",.42,{words:["oak","mese","natural oak","dogal mese","parquet","parke"]}),w("floor-oak-light","floor","A\xE7\u0131k me\u015Fe parke","pale oak boards","planks",2.4,"#ddc6a5",.5,{words:["light oak","pale oak","white oak","acik mese","light wood","acik ahsap","ash","disbudak","birch","hus"]}),w("floor-walnut","floor","Koyu ceviz parke","dark walnut boards","planks",2.4,"#6e482f",.36,{words:["walnut","dark walnut","ceviz","koyu ceviz","dark wood","koyu ahsap","dark parquet","koyu parke"]}),w("floor-smoked","floor","F\xFCme me\u015Fe parke","smoked oak boards","planks",2.4,"#7d6857",.45,{words:["smoked oak","fume mese","grey oak","gray oak","gri mese"]}),w("floor-herring-oak","floor","Bal\u0131ks\u0131rt\u0131 me\u015Fe","oak herringbone","herring",1.2,"#c59c70",.38,{words:["herringbone","oak herringbone","baliksirti","balik sirti","chevron"]}),w("floor-herring-walnut","floor","Bal\u0131ks\u0131rt\u0131 ceviz","walnut herringbone","herring",1.2,"#75492d",.32,{words:["walnut herringbone","dark herringbone","ceviz baliksirti","koyu baliksirti"]}),w("floor-marble","floor","Beyaz mermer","white marble slabs","marbletile",2.4,"#f3f0ea",.12,{words:["marble","white marble","mermer","beyaz mermer","calacatta","carrara"]}),w("floor-travertine","floor","Traverten","travertine slabs","travertile",2.4,"#ddcdb4",.38,{words:["travertine","traverten","limestone","kirectasi"]}),w("floor-terrazzo","floor","Terrazzo","terrazzo","terrazzo",1.2,"#e6e0d6",.28,{words:["terrazzo","mozaik"]}),w("floor-concrete","floor","Mikro beton","polished concrete","concrete",3,"#a9a59e",.44,{words:["concrete","beton","cement","microcement","mikro beton","mikrobeton"]}),w("floor-carpet","floor","Bej hal\u0131 kaplama","beige carpet","pile",.6,"#cdbfa9",1,{words:["carpet","fitted carpet","hali kaplama","halifleks"]}),w("floor-tile","floor","Gri porselen karo","grey porcelain tiles","tiles",1.2,"#cbc7be",.3,{words:["tile","tiles","porcelain","ceramic tile","karo","seramik","fayans","porselen"]}),w("paint","wall","Mat boya","matt paint","plaster",1.6,"#f0ece5",.92,{tint:!0,words:["paint","boya","matt paint","mat boya"]}),w("limewash","wall","Kire\xE7 badana","limewash","limewash",3,"#d9cfc0",.95,{tint:!0,words:["limewash","lime wash","kirec badana","badana","textured paint"]}),w("wall-wood","wall","Ah\u015Fap lambri","timber panelling","slats",.9,"#9a7350",.5,{words:["panelling","paneling","wood panel","wood panels","slats","lambri","ahsap panel","ahsap kaplama"]}),w("wall-brick","wall","Tu\u011Fla","brick","brick",1.6,"#a9674c",.92,{words:["brick","bricks","tugla","exposed brick"]}),w("wall-marble","wall","Mermer kaplama","marble wall","marble",2.4,"#f1eee8",.14,{words:["marble","mermer"]}),w("wall-tile","wall","Duvar karosu","wall tiles","tiles",1.2,"#dedbd2",.25,{words:["tile","tiles","karo","fayans","seramik"]}),w("wall-concrete","wall","Br\xFCt beton","raw concrete","concrete",3,"#b3afa8",.8,{words:["concrete","beton","brut beton"]}),w("linen","fabric","Keten","linen","linen",.32,"#d8cdbb",.95,{tint:!0,words:["linen","keten","cotton","pamuk","fabric","kumas"]}),w("boucle","fabric","Buklet","boucl\xE9","boucle",.3,"#eee7da",1,{tint:!0,words:["boucle","buklet","bukle","teddy"]}),w("velvet","fabric","Kadife","velvet","velvet",.5,"#2f5a55",.72,{tint:!0,sheen:1,words:["velvet","kadife"]}),w("wool","fabric","Y\xFCn","wool","weave",.36,"#b9ae9e",1,{tint:!0,words:["wool","yun","felt","kece"]}),w("leather","fabric","Deri","leather","leather",.5,"#9a5b34",.46,{tint:!0,words:["leather","deri"]}),w("pile","fabric","Havl\u0131 dokuma","soft pile","pile",.6,"#d9cdb8",1,{tint:!0,words:["pile","havli"]}),w("stripe","fabric","\xC7izgili dokuma","striped weave","stripe",.8,"#e4dccd",1,{tint:!0,words:["striped","stripe","cizgili"]}),w("berber","fabric","Berberi desen","Berber pattern","berber",2,"#efe9dd",1,{tint:!0,words:["berber","berberi","moroccan","fas"]}),w("oak","wood","Me\u015Fe","oak","wood",1.1,"#c49a6c",.5,{words:["oak","mese","wood","ahsap"]}),w("oak-light","wood","A\xE7\u0131k me\u015Fe","pale oak","wood",1.1,"#dcc3a0",.55,{words:["light oak","pale oak","acik mese","light wood","acik ahsap","birch","ash","pine","cam agaci"]}),w("walnut","wood","Ceviz","walnut","wood",1.1,"#70492f",.42,{words:["walnut","ceviz","dark walnut","koyu ceviz","dark wood","koyu ahsap"]}),w("black-oak","wood","Siyah me\u015Fe","black oak","wood",1.1,"#2f2a27",.5,{words:["black oak","black wood","siyah mese","siyah ahsap","ebony","abanoz"]}),w("marble-white","stone","Beyaz mermer","white marble","marble",1.6,"#f3f0ea",.1,{words:["marble","white marble","mermer","beyaz mermer"]}),w("marble-black","stone","Siyah mermer","black marble","marbledark",1.6,"#ffffff",.09,{words:["black marble","siyah mermer","nero"]}),w("marble-green","stone","Ye\u015Fil mermer","green marble","marbledark",1.6,"#6fae8c",.1,{words:["green marble","yesil mermer"]}),w("travertine","stone","Traverten","travertine","travertine",1.6,"#dccbb1",.4,{words:["travertine","traverten"]}),w("quartz","stone","Beyaz kuvars","white quartz","quartz",.8,"#eeebe5",.16,{words:["quartz","kuvars"]}),w("black-metal","metal","Siyah metal","black metal","flat",1,"#1d1b1a",.42,{metal:.6,words:["black metal","siyah metal","iron","demir"]}),w("brass","metal","Pirin\xE7","brass","brushed",.4,"#c69a4e",.24,{metal:1,words:["brass","gold","pirinc","altin","golden"]}),w("bronze","metal","Bronz","bronze","brushed",.4,"#6a5040",.34,{metal:.9,words:["bronze","bronz"]}),w("chrome","metal","Krom","chrome","flat",1,"#d8dbdd",.1,{metal:1,words:["chrome","krom","steel","celik"]}),w("lacquer","lacquer","Mat lake","matt lacquer","flat",1,"#f0ede7",.45,{tint:!0,words:["lacquer","lake","painted","boyali"]}),w("ceramic","fixed","Seramik","ceramic","flat",1,"#f4f2ee",.12,{tint:!0}),w("mirror","fixed","Ayna","mirror","flat",1,"#eef2f2",.02,{metal:1}),w("screen","fixed","Ekran","screen","flat",1,"#0a0b0c",.12),w("glass","fixed","Cam","glass","flat",1,"#eef6f5",.02,{glass:!0}),w("leaf","fixed","Yaprak","leaf","leaf",.4,"#4d7539",.5,{tint:!0,thin:!0}),w("leaf-olive","fixed","Zeytin yapra\u011F\u0131","olive leaf","leaf",.4,"#7d8a64",.6,{thin:!0}),w("bark","fixed","Dal","stem","wood",.5,"#7d6a55",.9),w("soil","fixed","Toprak","soil","pile",.3,"#3a2f28",1),w("paper","fixed","K\xE2\u011F\u0131t","paper","flat",1,"#ece6da",.9,{tint:!0}),w("sheer","fixed","T\xFCl","sheer","linen",.3,"#f7f4ee",1,{sheer:.55,thin:!0,tint:!0}),w("shade","fixed","Abajur","lamp shade","linen",.3,"#fff1da",1,{glow:1,tint:!0}),w("bulb","fixed","I\u015F\u0131k","light","flat",1,"#ffffff",1,{glow:4}),w("art","fixed","Resim","picture","art",1,"#ffffff",.85),w("deck","fixed","Balkon d\xF6\u015Femesi","balcony decking","deck",1.2,"#a78e73",.7),w("facade","fixed","Sinterlenmi\u015F ta\u015F","sintered stone","facade",3.2,"#ddd0be",.7),w("frame","fixed","Bronz do\u011Frama","bronze window frame","flat",1,"#3a332f",.42,{metal:.5}),w("spot","fixed","Spot","downlight","flat",1,"#fff4e4",1,{glow:9}),w("block","fixed","Yap\u0131","structure","flat",1,"#8a8580",1),w("trim","fixed","Beyaz s\xFCp\xFCrgelik","white trim","flat",1,"#f3f1ec",.5)],nu=Object.assign(Object.create(null),Object.fromEntries(fa.map(o=>[o.id,o])));var au=[["#f0ece5","k\u0131r\u0131k beyaz","off-white",["off white","off-white","kirik beyaz","ivory","fildisi","warm white","ekru","ecru"]],["#f5f4f1","beyaz","white",["white","beyaz"]],["#e4d8c4","krem","cream",["cream","krem"]],["#cfbfa6","bej","beige",["beige","bej","sand","kum","oat","kum rengi"]],["#b9ada0","greige","greige",["greige","vizon","taupe","mink"]],["#a9a8a4","gri","grey",["grey","gray","gri","light grey","light gray","acik gri"]],["#4b4a49","antrasit","charcoal",["charcoal","antrasit","dark grey","dark gray","koyu gri","anthracite","fume"]],["#232120","siyah","black",["black","siyah"]],["#5b3b28","kahverengi","brown",["brown","kahverengi","kahve","chocolate","cikolata"]],["#a65f38","taba","tan",["tan","taba","cognac","konyak","camel","caramel","karamel"]],["#b8674a","kiremit","terracotta",["terracotta","terra cotta","kiremit","rust","pas rengi"]],["#8c2f2f","bordo","burgundy",["burgundy","bordo","wine","maroon","sarap"]],["#b03a34","k\u0131rm\u0131z\u0131","red",["red","kirmizi"]],["#d98a3d","turuncu","orange",["orange","turuncu"]],["#d2a63c","hardal","mustard",["mustard","hardal","ochre","okra"]],["#e6c85a","sar\u0131","yellow",["yellow","sari"]],["#a4b096","ada\xE7ay\u0131","sage",["sage","adacayi","sage green","ada cayi","light green","acik yesil","mint"]],["#5d6b45","zeytin ye\u015Fili","olive",["olive","zeytin","zeytin yesili","haki","khaki"]],["#2f5a4b","z\xFCmr\xFCt","emerald",["emerald","zumrut","dark green","koyu yesil","forest green"]],["#5c8a5a","ye\u015Fil","green",["green","yesil"]],["#2f6d72","petrol","teal",["teal","petrol","turquoise","turkuaz"]],["#9db7c9","a\xE7\u0131k mavi","light blue",["light blue","acik mavi","pale blue","sky blue","bebek mavisi"]],["#2a3a57","lacivert","navy",["navy","lacivert","dark blue","koyu mavi","navy blue"]],["#4a6f9e","mavi","blue",["blue","mavi"]],["#8f80c9","s\xFCsen","iris",["iris","lavender","lavanta","lila","lilac","purple","mor","violet"]],["#dcb3aa","pudra","blush",["blush","pudra","pink","pembe","rose","gul kurusu"]]].map(([o,t,r,e])=>({hex:o,tr:t,en:r,words:e}));var _=(o,t,r,e,n,i,a={})=>({id:o,cat:t,tr:r,en:e,size:n,slots:i,build:a.build||t,styles:[],lies:"floor",words:[],...a});var ha=[_("sofa-track","sofa","Modern kanepe","modern sofa",[2.3,.8,.95],{seat:["fabric","linen#cbbfae"],cushion:["fabric","boucle#eae2d4"],accent:["fabric","wool#8d7f6f"],legs:["wood","black-metal"]},{build:"sofaTrack",widths:[1.6,3.2],styles:["modern","warm","japandi"],words:["modern sofa","modern kanepe"]}),_("sofa-velvet","sofa","Dilimli kadife kanepe","channelled velvet sofa",[2.4,.78,.98],{seat:["fabric","velvet#2f5a55"],accent:["fabric","velvet#c9b28a"],legs:["metal","brass"]},{build:"sofaChannel",widths:[1.8,3.2],styles:["luxury"],words:["velvet sofa","kadife kanepe","channel sofa","luks kanepe"]}),_("sofa-oak","sofa","Ah\u015Fap iskeletli kanepe","wood-framed sofa",[2.1,.78,.86],{seat:["fabric","wool#c9c4b8"],accent:["fabric","linen#8fa3a3"],frame:["wood","oak-light"]},{build:"sofaFrame",widths:[1.5,2.8],styles:["scandinavian","japandi"],words:["wooden sofa","wood sofa","scandinavian sofa","iskandinav kanepe","ahsap kanepe"]}),_("sofa-leather","sofa","Deri kanepe","leather sofa",[2.2,.76,.94],{seat:["fabric","leather#9a5b34"],accent:["fabric","linen#3f3d3a"],legs:["metal","black-metal"]},{build:"sofaTrack",widths:[1.6,3.2],styles:["industrial"],words:["leather sofa","leather couch","deri kanepe","deri koltuk"]}),_("sofa-corner","sofa","K\xF6\u015Fe kanepe","corner sofa",[2.7,.78,1.65],{seat:["fabric","boucle#e6dfd2"],cushion:["fabric","linen#d5cbbb"],accent:["fabric","wool#6e7f78"],legs:["wood","black-metal"]},{build:"sofaCorner",widths:[2.3,3.2],styles:["modern"],words:["corner sofa","l shaped sofa","l-shaped sofa","sectional","kose kanepe","kose koltuk","l koltuk","l kanepe"]}),_("chair-tub","armchair","Yuvarlak buklet koltuk","round boucl\xE9 armchair",[.82,.74,.8],{seat:["fabric","boucle#eee7da"],legs:["wood","walnut"]},{build:"chairTub",styles:["luxury","modern","warm"],words:["boucle chair","round armchair","buklet koltuk","yuvarlak koltuk"]}),_("chair-oak","armchair","Ah\u015Fap kollu koltuk","wood-armed lounge chair",[.7,.78,.76],{seat:["fabric","linen#b9b7ab"],frame:["wood","oak-light"]},{build:"chairFrame",styles:["scandinavian","japandi","industrial"],words:["wooden armchair","scandinavian chair","ahsap koltuk"]}),_("coffee-oak","coffee","Me\u015Fe orta sehpa","oak coffee table",[1.1,.36,.65],{top:["wood","oak"],legs:["wood","oak"]},{build:"coffeeSlab",styles:["modern","scandinavian","warm"],words:["wooden coffee table","oak coffee table","ahsap sehpa","mese sehpa"]}),_("coffee-marble","coffee","Yuvarlak mermer sehpa","round marble coffee table",[.9,.34,.9],{top:["stone","marble-white"],legs:["metal","brass"]},{build:"coffeeRound",styles:["luxury"],words:["marble coffee table","round coffee table","mermer sehpa","yuvarlak sehpa"]}),_("coffee-nest","coffee","\u0130kili yuvarlak sehpa","pair of round coffee tables",[1.05,.42,.75],{top:["wood","walnut"],small:["stone","travertine"],legs:["wood","walnut"]},{build:"coffeeNest",styles:["japandi","warm"],words:["nesting tables","nest of tables","ikili sehpa"]}),_("coffee-steel","coffee","Metal ayakl\u0131 sehpa","steel-framed coffee table",[1.1,.38,.6],{top:["wood","walnut"],legs:["metal","black-metal"]},{build:"coffeeFrame",styles:["industrial"],words:["industrial coffee table","metal coffee table","metal sehpa"]}),_("side-drum","side","Yan sehpa","side table",[.42,.5,.42],{top:["stone","travertine"],legs:["metal","black-metal"]},{build:"sideDrum",styles:["luxury","modern","warm"]}),_("tv-low","tv","Al\xE7ak TV \xFCnitesi","low TV unit",[1.8,1.55,.42],{body:["wood","oak"],base:["metal","black-metal"]},{build:"tvLow",widths:[1.4,2.8],styles:["modern","scandinavian","japandi","warm"]}),_("tv-fluted","tv","\xC7\u0131tal\u0131 TV \xFCnitesi","fluted TV unit",[2,1.55,.42],{body:["wood","walnut"],top:["stone","marble-white"],base:["metal","brass"]},{build:"tvFluted",widths:[1.4,2.8],styles:["luxury","industrial"],words:["fluted tv unit","citali tv unitesi"]}),_("rug-plain","rug","D\xFCz dokuma hal\u0131","plain woven rug",[2.5,.012,2.9],{pile:["fabric","pile#d9cdb8"]},{lies:"rug",styles:["modern","warm","luxury","industrial"],build:"rug",free:[[1.2,4],[1.2,4]]}),_("rug-berber","rug","Berberi hal\u0131","Berber rug",[2.5,.018,2.9],{pile:["fabric","berber"]},{lies:"rug",styles:["scandinavian"],build:"rug",free:[[1.2,4],[1.2,4]],words:["berber rug","moroccan rug","berberi hali"]}),_("rug-stripe","rug","\xC7izgili kilim","striped flat-weave",[2.5,.01,2.9],{pile:["fabric","stripe"]},{lies:"rug",styles:["japandi"],build:"rug",free:[[.7,4],[1.2,4]],words:["kilim","striped rug","cizgili hali"]}),_("lamp-drum","lamp","Kuma\u015F abajurlu lambader","drum floor lamp",[.4,1.55,.4],{shade:["fixed","shade"],stem:["metal","black-metal"]},{build:"lampDrum",light:{k:2700,lm:900,at:[0,1.4,0],r:.11},styles:["modern","warm","luxury","scandinavian"]}),_("lamp-arc","lamp","Kavisli lambader","arc lamp",[1.15,2,.4],{shade:["metal","brass"],stem:["metal","brass"],base:["stone","marble-black"]},{build:"lampArc",light:{k:2700,lm:1e3,at:[.42,1.5,0],r:.08},styles:["luxury","industrial"],words:["arc lamp","kavisli lambader"]}),_("lamp-paper","lamp","K\xE2\u011F\u0131t lambader","paper lantern lamp",[.42,1.45,.42],{shade:["fixed","shade"],stem:["wood","oak-light"]},{build:"lampPaper",light:{k:2700,lm:800,at:[0,.95,0],r:.15},styles:["japandi"],words:["paper lamp","kagit lambader"]}),_("plant-rubber","plant","Kau\xE7uk bitkisi","rubber plant",[.75,1.7,.75],{pot:["lacquer","lacquer#5b524b"],leaf:["fixed","leaf"]},{build:"plantRubber",foot:[.45,.45],styles:["modern","warm","industrial","scandinavian"]}),_("plant-olive","plant","Zeytin a\u011Fac\u0131","olive tree",[.95,2,.95],{pot:["stone","travertine"],leaf:["fixed","leaf-olive"]},{build:"plantOlive",foot:[.5,.5],styles:["luxury","japandi"],words:["olive tree","zeytin agaci"]}),_("shelf-open","shelf","A\xE7\u0131k kitapl\u0131k","open bookcase",[1.2,1.95,.34],{frame:["wood","oak"],back:["metal","black-metal"]},{build:"shelfOpen",widths:[.8,2.4],styles:["modern","scandinavian","industrial","japandi","warm","luxury"]}),_("kitchen-run","kitchen","Mutfak dolaplar\u0131","kitchen units",[3.9,2.3,.62],{front:["lacquer","lacquer#77706a"],top:["stone","quartz"]},{build:"kitchenRun",fixed:!0}),_("kitchen-island","island","Mutfak adas\u0131","kitchen island",[1.6,.93,.85],{front:["lacquer","lacquer#77706a"],top:["stone","quartz"],stool:["fabric","linen#d8cdbb"]},{build:"island",fixed:!0,front:.38}),_("dining-oak","dining","Me\u015Fe yemek masas\u0131","oak dining table",[.9,.75,1.6],{top:["wood","oak"],chair:["fabric","linen#d8cdbb"],legs:["wood","oak"]},{build:"diningSlab",seats:4,styles:["modern","warm"],sides:.36,words:["oak dining table","ahsap masa"]}),_("dining-marble","dining","Mermer yemek masas\u0131","marble dining table",[.95,.75,1.7],{top:["stone","marble-white"],chair:["fabric","velvet#8a7a63"],legs:["metal","brass"]},{build:"diningPedestal",seats:4,styles:["luxury"],sides:.38,words:["marble dining table","mermer masa","mermer yemek masasi"]}),_("dining-round","dining","Yuvarlak yemek masas\u0131","round dining table",[1.1,.75,1.1],{top:["wood","oak-light"],chair:["wood","oak-light"],legs:["wood","oak-light"]},{build:"diningRound",seats:4,styles:["scandinavian","japandi"],sides:.38,ends:.38,words:["round table","round dining table","yuvarlak masa"]}),_("dining-steel","dining","Metal ayakl\u0131 masa","steel-legged dining table",[.9,.75,1.6],{top:["wood","walnut"],chair:["fabric","leather#5a3a26"],legs:["metal","black-metal"]},{build:"diningSlab",seats:4,styles:["industrial"],sides:.36}),_("pendant-globe","pendant","Cam k\xFCre sark\u0131t","glass globe pendants",[.9,.9,.26],{stem:["metal","brass"]},{build:"pendantGlobe",lies:"ceiling",light:{k:2700,lm:900,at:[0,-.78,0],r:.12},styles:["luxury","warm"]}),_("pendant-dome","pendant","Metal kubbe sark\u0131t","dome pendant",[.44,.95,.44],{shade:["metal","black-metal"]},{build:"pendantDome",lies:"ceiling",light:{k:2900,lm:900,at:[0,-.86,0],r:.08},styles:["modern","industrial","scandinavian"]}),_("pendant-paper","pendant","K\xE2\u011F\u0131t k\xFCre sark\u0131t","paper globe pendant",[.55,.85,.55],{shade:["fixed","shade"]},{build:"pendantPaper",lies:"ceiling",light:{k:2700,lm:1e3,at:[0,-.62,0],r:.2},styles:["japandi"]}),_("bed-soft","bed","D\xF6\u015Femeli yatak","upholstered bed",[1.8,1.1,2.1],{frame:["fabric","linen#b9ae9e"],sheet:["fabric","linen#f4f0e8"],duvet:["fabric","linen#e6dfd2"],throw:["fabric","wool#8d7f6f"]},{build:"bedSoft",widths:[1.4,2],styles:["modern","warm"]}),_("bed-channel","bed","Dilimli kadife ba\u015Fl\u0131kl\u0131 yatak","velvet channel bed",[1.8,1.3,2.12],{frame:["fabric","velvet#54665f"],sheet:["fabric","linen#f7f4ee"],duvet:["fabric","velvet#e4d9c6"],throw:["fabric","velvet#b49a6a"]},{build:"bedChannel",widths:[1.4,2],styles:["luxury"],words:["velvet bed","kadife yatak"]}),_("bed-oak","bed","Ah\u015Fap yatak","wooden bed",[1.8,.95,2.1],{frame:["wood","oak-light"],sheet:["fabric","linen#f7f5f0"],duvet:["fabric","linen#d5d6cf"],throw:["fabric","wool#93a5a2"]},{build:"bedWood",widths:[1.4,2],styles:["scandinavian","japandi","industrial"],words:["wooden bed","ahsap yatak"]}),_("bedside-box","bedside","Komodin","bedside table",[.45,.88,.42],{body:["wood","oak"],shade:["fixed","shade"],stem:["metal","brass"]},{build:"bedsideBox",light:{k:2700,lm:380,at:[0,.77,0],r:.07},styles:["modern","luxury","scandinavian","japandi","industrial","warm"]}),_("wardrobe-plain","wardrobe","Gard\u0131rop","wardrobe",[2.4,2.4,.6],{front:["lacquer","lacquer#ece8e0"],pull:["metal","bronze"]},{build:"wardrobe",widths:[1,3.2],styles:["modern","luxury","scandinavian","japandi","industrial","warm"]}),_("desk-slim","desk","\xC7al\u0131\u015Fma masas\u0131","desk",[1.1,.75,.56],{top:["wood","oak"],legs:["metal","black-metal"],chair:["fabric","wool#b9ae9e"]},{build:"desk",widths:[.9,1.8],front:.42,light:{k:3e3,lm:350,at:[.36,1.06,-.12],r:.05},styles:["modern","luxury","scandinavian","japandi","industrial","warm"]}),_("console-slim","console","Konsol","console table",[.9,.8,.35],{top:["wood","walnut"],legs:["metal","black-metal"]},{build:"console",widths:[.7,1.6],styles:["modern","luxury","scandinavian","japandi","industrial","warm"]}),...["Kum tepeleri|dunes","Mavi ufuk|blue horizon","\xDC\xE7 ta\u015F|three stones","F\u0131r\xE7a izi|brushwork"].map((o,t)=>{let[r,e]=o.split("|");return _("art-"+(t+1),"art","Tablo: "+r,"picture: "+e,[1.2,.8,.035],{frame:["wood",["oak","black-oak","walnut","brass"][t]]},{build:"art",p:{n:t},lies:"wall",hang:1.55,widths:[.5,1.8],styles:["modern","warm","japandi","luxury","scandinavian","industrial"]})}),_("curtain-sheer","curtain","T\xFCl perde","sheer curtains",[2,2.5,.12],{cloth:["fixed","sheer"],rail:["metal","black-metal"]},{build:"curtain",lies:"window",styles:["modern","scandinavian","japandi","industrial","warm"]}),_("curtain-heavy","curtain","Kal\u0131n perde ve t\xFCl","drapes over sheers",[2,2.5,.2],{cloth:["fixed","sheer"],drape:["fabric","velvet#b7a58b"],rail:["metal","brass"]},{build:"curtain",p:{heavy:!0},lies:"window",styles:["luxury"],words:["drapes","heavy curtains","velvet curtains","kalin perde","kadife perde","fon perde"]}),_("tub","bath","K\xFCvet","bathtub",[1.7,.56,.75],{body:["fixed","ceramic"]},{build:"tub",fixed:!0}),_("shower","bath","Du\u015F","shower",[1.4,2.1,1],{body:["fixed","ceramic"]},{build:"shower",fixed:!0}),_("vanity","bath","Lavabo dolab\u0131","vanity unit",[.9,1.95,.5],{body:["wood","walnut"],top:["stone","quartz"]},{build:"vanity",fixed:!0}),_("wc","bath","Klozet","toilet",[.38,1.1,.56],{body:["fixed","ceramic"]},{build:"wc",fixed:!0}),_("utility-run","utility","Kiler dolaplar\u0131","utility units",[2.9,2.3,.5],{front:["lacquer","lacquer#ece8e0"],top:["stone","quartz"]},{build:"utility",fixed:!0}),_("outdoor-set","outdoor","Balkon tak\u0131m\u0131","balcony set",[1.7,.8,.8],{frame:["metal","black-metal"],seat:["fabric","linen#d8cdbb"]},{build:"outdoor",styles:["modern"]}),_("planter-long","planter","Balkon saks\u0131s\u0131","balcony planter",[.45,.95,1.1],{pot:["lacquer","lacquer#5b524b"],leaf:["fixed","leaf"]},{build:"planter",styles:["modern"]})],Ki=Object.assign(Object.create(null),Object.fromEntries(ha.map(o=>[o.id,o])));var{sin:cu,cos:lu,abs:pu,min:du,max:fu,sqrt:hu,PI:mu,hypot:gu,floor:bu}=Math;var{min:Au,max:$u,round:Pu}=Math;var Br=["living","kitchen","bed1","bed2","bed3","bath","ensuite","hall","utility","balcony"],Zi=o=>o==="kitchen"?0:Br.indexOf(o);var Ji=.04,Re=class{constructor({canvas:t,base:r,meta:e,phone:n}){this.canvas=t,this.base=r,this.meta=e,this.phone=n;let i=this.gl=t.getContext("webgl2",{antialias:!1,depth:!1,stencil:!1,alpha:!1,preserveDrawingBuffer:!0,powerPreference:"high-performance"});if(!i)throw new Error("no WebGL 2 in a worker");if(this.wide=!!i.getExtension("EXT_color_buffer_float"),!this.wide)throw new Error("no float pictures");this.blend32=!!i.getExtension("EXT_float_blend"),this.par=i.getExtension("KHR_parallel_shader_compile"),i.getExtension("OES_texture_float_linear"),this.vao=i.createVertexArray(),this.texSize=n?512:1024,this.layers=new Map,this.plates=new Map,this.tex={};let a=i.getExtension("WEBGL_debug_renderer_info");this.card=a?i.getParameter(a.UNMASKED_RENDERER_WEBGL):""}async programs(){let t=this.gl,r=n=>{let i=t.createProgram();for(let[a,u]of[[t.VERTEX_SHADER,Fi],[t.FRAGMENT_SHADER,n]]){let s=t.createShader(a);t.shaderSource(s,u),t.compileShader(s),t.attachShader(i,s)}return t.linkProgram(i),i},e=this.P={trace:r(Gi),show:r(Wi),knee:r(Xi),filter:r(Yi)};if(this.par)for(let n of Object.values(e))for(;!t.getProgramParameter(n,this.par.COMPLETION_STATUS_KHR);)await new Promise(i=>setTimeout(i,12));this.U={};for(let[n,i]of Object.entries(e)){if(!t.getProgramParameter(i,t.LINK_STATUS))throw new Error(n+": "+(t.getProgramInfoLog(i)||t.getAttachedShaders(i).map(s=>t.getShaderInfoLog(s)).join(" ")||"did not link").slice(0,400));let a=this.U[n]={},u=t.getProgramParameter(i,t.ACTIVE_UNIFORMS);for(let s=0;s<u;s++){let l=t.getActiveUniform(i,s).name;a[l]=t.getUniformLocation(i,l)}}}_list(t,r,e=2048,n=0){let i=this.gl,a=n||Math.max(1,Math.ceil(r.length/4/e)),u=r.length===e*a*4?r:(()=>{let p=new Float32Array(e*a*4);return p.set(r),p})(),s=this.tex[t],l=s&&s.h===a&&s.w===e?s.t:i.createTexture();if(s&&s.t!==l&&i.deleteTexture(s.t),i.bindTexture(i.TEXTURE_2D,l),!s||s.t!==l){i.texStorage2D(i.TEXTURE_2D,1,i.RGBA32F,e,a);for(let[p,c]of[[i.TEXTURE_MIN_FILTER,i.NEAREST],[i.TEXTURE_MAG_FILTER,i.NEAREST],[i.TEXTURE_WRAP_S,i.CLAMP_TO_EDGE],[i.TEXTURE_WRAP_T,i.CLAMP_TO_EDGE]])i.texParameteri(i.TEXTURE_2D,p,c)}i.texSubImage2D(i.TEXTURE_2D,0,0,0,e,a,i.RGBA,i.FLOAT,u),this.tex[t]={t:l,w:e,h:a}}async _image(t,r,e){let n=await fetch(t);if(!n.ok)throw new Error(t);return createImageBitmap(await n.blob(),{resizeWidth:r,resizeHeight:r,resizeQuality:"high",imageOrientation:e?"flipY":"none",premultiplyAlpha:"none",colorSpaceConversion:"none"})}_stack(t,r,e,n){let i=this.gl,a=i.createTexture();i.bindTexture(i.TEXTURE_2D_ARRAY,a),i.texStorage3D(i.TEXTURE_2D_ARRAY,Math.floor(Math.log2(t))+1,e,t,t,r);for(let[u,s]of[[i.TEXTURE_MIN_FILTER,i.LINEAR_MIPMAP_LINEAR],[i.TEXTURE_MAG_FILTER,i.LINEAR],[i.TEXTURE_WRAP_S,n],[i.TEXTURE_WRAP_T,n]])i.texParameteri(i.TEXTURE_2D_ARRAY,u,s);return a}async _surfaces(t){let r=t.filter(u=>!this.layers.has(u));if(!r.length&&this.colors)return;let e=this.gl,n=[...new Set([...this.layers.keys(),...r])],i=this.texSize,a=await Promise.all(n.map(u=>Promise.all([this._image(`${this.base}tex/${u}-c.webp`,i,/^art/.test(u)),this._image(`${this.base}tex/${u}-n.webp`,i,/^art/.test(u))])));for(let u of[this.colors,this.reliefs])u&&e.deleteTexture(u);this.layers.clear(),this.colors=this._stack(i,n.length,e.SRGB8_ALPHA8,e.REPEAT),n.forEach((u,s)=>{e.texSubImage3D(e.TEXTURE_2D_ARRAY,0,0,0,s,i,i,1,e.RGBA,e.UNSIGNED_BYTE,a[s][0]),this.layers.set(u,s)}),e.generateMipmap(e.TEXTURE_2D_ARRAY),this.reliefs=this._stack(i,n.length,e.RGBA8,e.REPEAT),n.forEach((u,s)=>e.texSubImage3D(e.TEXTURE_2D_ARRAY,0,0,0,s,i,i,1,e.RGBA,e.UNSIGNED_BYTE,a[s][1])),e.generateMipmap(e.TEXTURE_2D_ARRAY);for(let u of a)for(let s of u)s.close()}async _plate(t){let r=this.plates.get(t);if(r)return this.plates.delete(t),this.plates.set(t,r),r;let e=this.gl,n=this.phone?768:1536,i=await Promise.all(ji.map(u=>this._image(`${this.base}out/${t}-${u}.webp`,n))),a=this._stack(n,6,e.SRGB8_ALPHA8,e.CLAMP_TO_EDGE);for(i.forEach((u,s)=>{e.texSubImage3D(e.TEXTURE_2D_ARRAY,0,0,0,s,n,n,1,e.RGBA,e.UNSIGNED_BYTE,u),u.close()}),e.generateMipmap(e.TEXTURE_2D_ARRAY),this.plates.set(t,a);this.plates.size>3;){let[u,s]=this.plates.entries().next().value;if(u===t)break;e.deleteTexture(s),this.plates.delete(u)}return a}async scene(t){this.ready=!1,this.s=t;let r=t.n,e=new Float32Array(r*12),n=new Float32Array(r*16),i=t.mats.map(l=>l.glass?.86:l.sheer?.45+.3*l.sheer:l.lampPart?.9999:0);for(let l=0;l<r;l++){let p=l*9,c=l*12,d=l*6,f=l*16,h=t.corners,m=t.nor,x=t.uv;for(let b=0;b<3;b++)e[c+b]=h[p+b],e[c+4+b]=h[p+3+b]-h[p+b],e[c+8+b]=h[p+6+b]-h[p+b],n[f+b]=m[p+b],n[f+4+b]=m[p+3+b],n[f+8+b]=m[p+6+b];e[c+3]=t.mat[l],e[c+7]=i[t.mat[l]],e[c+11]=t.obj[l],n[f+3]=x[d],n[f+7]=x[d+1],n[f+11]=x[d+2],n[f+12]=x[d+3],n[f+13]=x[d+4],n[f+14]=x[d+5]}this._list("tNode",t.nodes),this._list("tTri",e),this._list("tAttr",n);let a=[...new Set(t.mats.map(l=>l.tex).filter(Boolean))];await this._surfaces(a);let u=new Uint8Array(t.mats.length);t.rooms&&u.set(t.rooms);let s=new Float32Array(5*1024*4);t.mats.forEach((l,p)=>s.set([...Hi(l,this.meta),u[p],l.glass?2:l.sheer?1:0,l.tex?this.layers.get(l.tex):-1,l.lampPart?1:0,0],p*20)),this._list("tMat",s,5,1024),t.nodes=t.corners=t.nor=t.uv=t.mat=t.obj=null,this.ready=!0}_target(t,r){if(this.w===t&&this.h===r)return;let e=this.gl;this.w=t,this.h=r,this.canvas.width=t,this.canvas.height=r;for(let a of["sum","clean","ping","pong"])if(this[a]){e.deleteFramebuffer(this[a].f);for(let u of this[a].t)e.deleteTexture(u)}let n=(a,u=!1)=>{let s=e.createFramebuffer(),l=a.map(p=>{let c=e.createTexture();return e.bindTexture(e.TEXTURE_2D,c),e.texStorage2D(e.TEXTURE_2D,u?Math.floor(Math.log2(Math.max(t,r)))+1:1,p,t,r),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,u?e.LINEAR_MIPMAP_LINEAR:e.NEAREST),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MAG_FILTER,u?e.LINEAR:e.NEAREST),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,e.CLAMP_TO_EDGE),c});if(e.bindFramebuffer(e.FRAMEBUFFER,s),l.forEach((p,c)=>e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0+c,e.TEXTURE_2D,p,0)),e.drawBuffers(l.map((p,c)=>e.COLOR_ATTACHMENT0+c)),e.checkFramebufferStatus(e.FRAMEBUFFER)!==e.FRAMEBUFFER_COMPLETE)throw new Error("no room for the pictures");return{f:s,t:l}},i=this.blend32?e.RGBA32F:e.RGBA16F;this.sum=n([i,e.RGBA16F,e.RGBA16F]),this.clean=n([e.RGBA16F]),this.ping=n([e.RGBA16F]),this.pong=n([e.RGBA16F],!0)}async begin(t,r,e,n=3){let i=this.gl;this.shot=e,this.n=0,this._target(t,r);let[a,u,s]=e.plates,l=await this._plate(a),p=a===u?l:await this._plate(u),c=new Float32Array(2048*4),d=this.s.windows.slice(0,60);d.forEach((k,C)=>c.set([k.axis==="x"?0:1,k.at,k.out,Zi(Br[k.room]),k.a,k.b,k.sill,k.head,e.sky,0,0,0],C*12));let f=this.s.lamps.slice(0,400);f.forEach((k,C)=>c.set([...k.pos,k.group+Math.min(.45,k.r/2),...k.color,k.down],(192+C*2)*4)),this._list("tLight",c,2048,1),this._list("tInfo",e.info,6,e.info.length/24);let[h,m,x]=e.probeSize;if(!this.probe){this.probe=i.createTexture(),i.bindTexture(i.TEXTURE_3D,this.probe),i.texStorage3D(i.TEXTURE_3D,1,i.RGBA16F,h,m,x);for(let[k,C]of[[i.TEXTURE_MIN_FILTER,i.LINEAR],[i.TEXTURE_MAG_FILTER,i.LINEAR],[i.TEXTURE_WRAP_S,i.CLAMP_TO_EDGE],[i.TEXTURE_WRAP_T,i.CLAMP_TO_EDGE],[i.TEXTURE_WRAP_R,i.CLAMP_TO_EDGE]])i.texParameteri(i.TEXTURE_3D,k,C)}i.bindTexture(i.TEXTURE_3D,this.probe),i.texSubImage3D(i.TEXTURE_3D,0,0,0,0,h,m,x,i.RGBA,i.HALF_FLOAT,e.probes),i.bindFramebuffer(i.FRAMEBUFFER,this.sum.f);for(let k=0;k<3;k++)i.clearBufferfv(i.COLOR,k,[0,0,0,0]);let b=this.U.trace,g=e.eye,y=Math.cos(g.pitch),E=[Math.sin(g.yaw)*y,Math.sin(g.pitch),Math.cos(g.yaw)*y],v=[-Math.cos(g.yaw),0,Math.sin(g.yaw)],P=[v[1]*E[2]-v[2]*E[1],v[2]*E[0]-v[0]*E[2],v[0]*E[1]-v[1]*E[0]],I=Math.tan(g.fov*Math.PI/360);i.useProgram(this.P.trace);let $=(k,C)=>i.uniform3f(b[k],...C);$("uPos",[g.x,g.y,g.z]),$("uF",E),$("uR",v),$("uU",P),i.uniform2f(b.uTan,I*(e.aspect||t/r),I),i.uniform2f(b.uSize,t,r),$("uSunDir",e.sun.dir),$("uSun",e.sun.color),$("uExposure",e.exposure),$("uProbeSize",e.probeSize),i.uniform1i(b.uWins,d.length),i.uniform1i(b.uLamps,f.length),i.uniform1i(b.uBounces,n),i.uniform1f(b.uLight,e.light),i.uniform1f(b.uMix,a===u?0:s),i.uniform1f(b.uGain,e.gain),i.uniform1f(b.uTexSize,this.texSize),i.uniform1f(b.uClamp,6/Math.max(...e.exposure)),this.bind=[["tNode",i.TEXTURE_2D,this.tex.tNode.t],["tTri",i.TEXTURE_2D,this.tex.tTri.t],["tAttr",i.TEXTURE_2D,this.tex.tAttr.t],["tMat",i.TEXTURE_2D,this.tex.tMat.t],["tInfo",i.TEXTURE_2D,this.tex.tInfo.t],["tLight",i.TEXTURE_2D,this.tex.tLight.t],["tProbe",i.TEXTURE_3D,this.probe],["tC",i.TEXTURE_2D_ARRAY,this.colors],["tN",i.TEXTURE_2D_ARRAY,this.reliefs],["tOutA",i.TEXTURE_2D_ARRAY,l],["tOutB",i.TEXTURE_2D_ARRAY,p]],this.bind.forEach(([k],C)=>i.uniform1i(b[k],C)),this.rows=this.rows||Math.max(8,Math.round(r/24))}_done(){let t=this.gl,r=t.fenceSync(t.SYNC_GPU_COMMANDS_COMPLETE,0);return t.flush(),new Promise(e=>{let n=()=>{t.clientWaitSync(r,0,0)===t.TIMEOUT_EXPIRED?setTimeout(n,1):(t.deleteSync(r),e())};n()})}async sample(t,r=14){let e=this.gl,n=0;for(;n<this.h;){let i=Math.min(this.h-n,this.rows),a=performance.now();e.useProgram(this.P.trace),e.bindVertexArray(this.vao),this.bind.forEach(([,s,l],p)=>{e.activeTexture(e.TEXTURE0+p),e.bindTexture(s,l)}),e.uniform1i(this.U.trace.uSample,this.n+1),e.bindFramebuffer(e.FRAMEBUFFER,this.sum.f),e.viewport(0,0,this.w,this.h),e.enable(e.SCISSOR_TEST),e.scissor(0,n,this.w,i),e.enable(e.BLEND),e.blendFunc(e.ONE,e.ONE),e.drawArrays(e.TRIANGLES,0,3),e.disable(e.BLEND),e.disable(e.SCISSOR_TEST),await this._done();let u=performance.now()-a;if(this.rows=Math.max(4,Math.min(this.h,Math.round(this.rows*Math.max(.5,Math.min(1.6,r/Math.max(.5,u)))))),n+=i,!t())return!1}return this.n++,!0}async read(){let t=this.gl,{w:r,h:e}=this,n=r*e*4,i=async c=>{let d=t.createBuffer();t.bindFramebuffer(t.FRAMEBUFFER,this.sum.f),t.readBuffer(t.COLOR_ATTACHMENT0+c),t.bindBuffer(t.PIXEL_PACK_BUFFER,d),t.bufferData(t.PIXEL_PACK_BUFFER,n*4,t.STREAM_READ),t.readPixels(0,0,r,e,t.RGBA,t.FLOAT,0),t.bindBuffer(t.PIXEL_PACK_BUFFER,null),await this._done();let f=new Float32Array(n);return t.bindBuffer(t.PIXEL_PACK_BUFFER,d),t.getBufferSubData(t.PIXEL_PACK_BUFFER,0,f),t.bindBuffer(t.PIXEL_PACK_BUFFER,null),t.deleteBuffer(d),f},a=await i(0),u=await i(1),s=await i(2),l=new Uint8ClampedArray(n),p=new Uint8ClampedArray(n);for(let c=0;c<n;c+=4){let d=1/Math.max(1,a[c+3]),f=1/Math.max(.001,u[c+3]);a[c+3]=1;for(let h=0;h<3;h++)u[c+h]=u[c+h]*f+Ji,a[c+h]*=d/u[c+h],l[c+h]=(u[c+h]-Ji)*255,p[c+h]=(s[c+h]*f*.5+.5)*255;l[c+3]=p[c+3]=255}return this.surface=u,{color:a,albedo:l,normal:p,w:r,h:e}}_pass(t,r,e,n){let i=this.gl,a=this.U[t];i.useProgram(this.P[t]),i.bindVertexArray(this.vao),n.forEach(([u,s],l)=>{i.activeTexture(i.TEXTURE0+l),i.bindTexture(i.TEXTURE_2D,s),i.uniform1i(a[u],l)}),e(a),i.bindFramebuffer(i.FRAMEBUFFER,r?r.f:null),i.viewport(0,0,this.w,this.h),i.drawArrays(i.TRIANGLES,0,3)}put(t){let r=this.gl,e=this.surface;for(let n=0;n<t.length;n+=4)for(let i=0;i<3;i++)t[n+i]*=e[n+i];r.bindTexture(r.TEXTURE_2D,this.clean.t[0]),r.texSubImage2D(r.TEXTURE_2D,0,0,0,this.w,this.h,r.RGBA,r.FLOAT,t)}filter(){let t=this.gl,r=3.2/Math.sqrt(Math.max(1,this.n))+.1,e=this.sum.t[0];for(let n=0;n<5;n++){let i=n===4?this.clean:n%2?this.pong:this.ping;this._pass("filter",i,a=>{t.uniform1f(a.uStep,2**n),t.uniform1f(a.uSharp,r),t.uniform1i(a.uFirst,n===0?1:0),t.uniform1i(a.uLast,n===4?1:0)},[["tIn",e],["tA",this.sum.t[1]],["tN",this.sum.t[2]]]),e=i.t[0]}}show(){let t=this.gl;return this._pass("knee",this.pong,()=>{},[["tLight",this.clean.t[0]]]),t.bindTexture(t.TEXTURE_2D,this.pong.t[0]),t.generateMipmap(t.TEXTURE_2D),this._pass("show",null,r=>{t.uniform2f(r.uSize,this.w,this.h),t.uniform1f(r.uGlow,this.shot.glow)},[["tLight",this.clean.t[0]],["tGlow",this.pong.t[0]]]),this.canvas.transferToImageBitmap()}};var ma=3e4,j=null,ct=null,Le="",Ue=0,De=null,Mr=Promise.resolve(),Q=null,Wt=!1,At=(o,t)=>postMessage(o,t||[]);async function ga({base:o,phone:t,meta:r}){Wt=t;try{j=new Re({canvas:new OffscreenCanvas(16,16),base:o,meta:r,phone:Wt}),await j.programs()}catch(n){At({t:"ready",ok:!1,why:String(n&&n.message||n)});return}let e=performance.now();try{if(!navigator.gpu)throw new Error("no WebGPU");let n=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});if(!n)throw new Error("no WebGPU adapter");let i=n.features.has("shader-f16")?["shader-f16"]:[],a=n.limits,u=await n.requestDevice({requiredFeatures:i,requiredLimits:{maxStorageBufferBindingSize:Math.min(a.maxStorageBufferBindingSize,1<<30),maxBufferSize:Math.min(a.maxBufferSize,1<<30)}});ct=await Ni(`${o}net/rt_hdr_alb_nrm${Wt?"_small":""}.tza`,{device:u},{aux:!0,hdr:!0,maxTileSize:Wt?256:512}),u.lost.then(()=>{ct=null,Le="the graphics device was lost"})}catch(n){ct=null,Le=String(n&&n.message||n)}At({t:"ready",ok:!0,neural:!!ct,why:Le,card:j.card,netMs:Math.round(performance.now()-e),info:ct?{...ct.getRuntimeInfo(),resources:void 0}:null})}var ba=(o,t)=>new Promise((r,e)=>{let n=ct.tileExecute({color:{data:o.color,width:o.w,height:o.h},albedo:new ImageData(o.albedo,o.w,o.h),normal:new ImageData(o.normal,o.w,o.h),done:i=>{Q=null,r(i.data)},error:i=>{Q=null,e(i)},progress(){if(!t()&&Q){let i=Q;Q=null,i(),r(null)}}});Q=()=>{n(),r(null)}});async function xa({id:o,w:t,h:r,shot:e,stages:n}){let i=()=>Ue===o;if(!i())return;let a=performance.now(),u={trace:0,clean:0};if(De){let p=De;De=null,await j.scene(p)}if(!j.ready)return;await j.begin(t,r,e),u.setup=Math.round(performance.now()-a);let s=n||(ct?Wt?[8,40]:[12,48,144]:Wt?[12,64]:[16,96,256]),l=s[s.length-1];for(let p=0;p<s.length;p++){if(p&&!n){let y=Math.floor(ma/(u.trace/j.n));y<s[p]&&(s[p]=Math.max(Math.round(s[p-1]*1.6),y),s.length=p+1,l=s[p])}let c=s[p],d=performance.now(),f=0;for(;j.n<c;){if(!await j.sample(i)||!i())return;let y=performance.now();y-f>160&&(f=y,At({t:"step",id:o,share:j.n/l*.95}))}u.trace+=performance.now()-d;let h=performance.now(),m=!1;if(ct){At({t:"step",id:o,share:c/l*.95,clean:!0});try{let y=await j.read();if(!i())return;let E=await ba(y,i);if(!E||!i())return;j.put(E),m=!0}catch(y){At({t:"log",what:"denoiser",message:String(y&&y.message||y)}),ct=null,Le=String(y&&y.message||y)}}m||j.filter();let x=performance.now()-h;if(u.clean+=x,!i())return;let b=j.show(),g=p===s.length-1;At({t:"picture",id:o,bitmap:b,final:g,neural:m,share:c/l*.95,samples:c,took:{setup:u.setup,trace:Math.round(u.trace),clean:Math.round(u.clean),lastClean:Math.round(x),samples:c,w:t,h:r}},[b])}}onmessage=({data:o})=>{if(o.t==="start")Mr=ga(o);else if(o.t==="scene")De=o.scene;else if(o.t==="stop"){if(Ue===o.id&&(Ue=0,Q)){let t=Q;Q=null,t()}}else if(o.t==="shot"){if(Ue=o.id,Q){let t=Q;Q=null,t()}Mr=Mr.then(()=>xa(o)).catch(t=>At({t:"failed",id:o.id,why:String(t&&t.message||t)}))}};
