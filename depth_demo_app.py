from pathlib import Path
import hashlib
import io
import time

import cv2
import numpy as np
import torch
import matplotlib
import streamlit as st
from huggingface_hub import hf_hub_download

from depth_anything_v2.dpt import DepthAnythingV2

ROOT = Path(__file__).resolve().parent
SIZE = 518
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    torch.set_num_threads(2)
st.set_page_config(page_title='单目深度估计与局部增强', page_icon='🔍', layout='wide')


@st.cache_resource
def load_model():
    model = DepthAnythingV2(encoder='vits', features=64,
                            out_channels=[48, 96, 192, 384])
    checkpoint = ROOT / 'checkpoints' / 'depth_anything_v2_vits.pth'
    if not checkpoint.is_file():
        checkpoint = hf_hub_download(
            repo_id='depth-anything/Depth-Anything-V2-Small',
            filename='depth_anything_v2_vits.pth'
        )
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def select_region_v2(img, depth):
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edge_map = cv2.Canny(gray, 50, 150).astype(np.float32) / 255
    depth = depth.astype(np.float32)
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx**2 + gy**2)
    grad = np.clip(grad / (np.percentile(grad, 95) + 1e-8), 0, 1)
    candidates = []
    for ratio in [0.3, 0.4, 0.5]:
        h, w = max(1, int(H * ratio)), max(1, int(W * ratio))
        for y in np.linspace(0, H-h, 5).astype(int):
            for x in np.linspace(0, W-w, 5).astype(int):
                e = edge_map[y:y+h, x:x+w].mean()
                g = grad[y:y+h, x:x+w].mean()
                candidates.append((int(x), int(y), w, h, ratio, float(e), float(g)))
    me = max(r[5] for r in candidates)
    mg = max(r[6] for r in candidates)
    def score(r):
        return 0.6 * r[5] / (me + 1e-8) + 0.4 * r[6] / (mg + 1e-8)
    best = max(candidates, key=score)
    return best[:4], best[4], score(best)


def align_depth_v2(local, global_crop):
    h, w = global_crop.shape
    local = cv2.resize(local, (w, h))
    ls = cv2.GaussianBlur(local, (9, 9), 0)
    gs = cv2.GaussianBlur(global_crop, (9, 9), 0)
    x = ls[::4, ::4].flatten()
    y = gs[::4, ::4].flatten()
    if np.std(x) <= 1e-6:
        return global_crop.copy(), False
    A = np.column_stack([x, np.ones_like(x)])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    aligned = a * local + b
    if a <= 0 or not np.isfinite(aligned).all():
        return global_crop.copy(), False
    return aligned, True


def create_weight_v2(region, shape):
    x, y, w, h = region
    H, W = shape
    border = max(2, int(min(h, w) * 0.1))
    border = min(border, max(1, min(h, w)//2))
    wx = np.ones(w, dtype=np.float32)
    wy = np.ones(h, dtype=np.float32)
    ramp = np.linspace(0, 1, border)
    ramp = ramp * ramp * (3 - 2 * ramp)
    if x > 0:
        wx[:border] = ramp
    if x+w < W:
        wx[-border:] = ramp[::-1]
    if y > 0:
        wy[:border] = ramp
    if y+h < H:
        wy[-border:] = ramp[::-1]
    return np.outer(wy, wx)


@torch.inference_mode()
def predict(model, img):
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    original = model.infer_image(img, SIZE)
    region, ratio, score = select_region_v2(img, original)
    x, y, w, h = region
    local = model.infer_image(img[y:y+h, x:x+w], SIZE)
    gc = original[y:y+h, x:x+w]
    aligned, valid = align_depth_v2(local, gc)
    enhanced = original.copy()
    if valid:
        weight = create_weight_v2(region, original.shape)
        enhanced[y:y+h, x:x+w] = ((1-weight)*gc + weight*np.maximum(aligned, 0))
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    elapsed = (time.perf_counter()-start)*1000
    memory = torch.cuda.max_memory_allocated()/1024**2 if DEVICE == 'cuda' else None
    return dict(original=original, enhanced=enhanced, region=region,
                ratio=ratio, score=score, valid=valid, elapsed=elapsed, memory=memory)


def colorize(depth, lo, hi):
    z = np.clip((depth-lo)/max(float(hi-lo), 1e-8), 0, 1)
    return (matplotlib.colormaps['Spectral_r'](z)[..., :3]*255).astype(np.uint8)


def png_bytes(rgb):
    ok, arr = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError('PNG编码失败')
    return arr.tobytes()


st.title('单目深度估计与自适应局部增强')
st.caption('Depth Anything V2 Small · 课程复现与扩展研究 · V2-Direct')
with st.sidebar:
    st.header('图像输入')
    st.caption(f'运行设备：{DEVICE.upper()} ｜ 全局 / 局部输入尺寸：518')
    upload = st.file_uploader('上传自定义图片', type=['jpg', 'jpeg', 'png'])
    samples = [f for folder in [ROOT/'assets'/'examples', ROOT/'my_images']
               if folder.is_dir() for f in sorted(folder.iterdir())
               if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
    sample = None
    if samples and upload is None:
        labels = [str(f.relative_to(ROOT)) for f in samples]
        default = next((i for i, f in enumerate(samples) if f.stem.lower() == 'demo15'), 0)
        idx = st.selectbox('或选择本地示例图片', range(len(samples)), index=default,
                           format_func=lambda i: labels[i])
        sample = samples[idx]
        st.caption('请选择未经拼接的原始照片，不要输入原图与深度图的合成图。')
    run = st.button('开始深度预测', type='primary', use_container_width=True)

st.subheader('数据集评价结果')
a,b,c = st.columns(3)
a.metric('整体点对准确率', '95.79%', '+0.63 个百分点')
b.metric('选区相关点对准确率', '97.41%', '+2.59 个百分点')
c.metric('抽样平均峰值显存', '327.48 MiB')
st.caption('前两项为 DA-2K 的 2066 个点对和其中 502 个选区相关点对的评价结果；显存来自 50 个图片条目的抽样测试。并非当前上传照片的准确率。')

raw = upload.getvalue() if upload is not None else (sample.read_bytes() if sample is not None else None)
if raw is None:
    st.info('请在左侧上传一张照片。')
    st.stop()
image_id = hashlib.sha256(raw).hexdigest()
img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
if img is None or min(img.shape[:2]) < 14:
    st.error('图片无法读取或尺寸过小。')
    st.stop()
if max(img.shape[:2]) > 6000 or img.shape[0]*img.shape[1] > 18000000:
    st.error('为避免演示设备内存不足，请先将图片缩小后再上传。')
    st.stop()
# Limit display image size on the shared CPU server, without changing model input settings.
if max(img.shape[:2])/min(img.shape[:2]) > 4:
    st.error('暂不支持宽高比超过4:1的图片，请先裁剪。')
    st.stop()
if max(img.shape[:2]) > 1600:
    factor = 1600/max(img.shape[:2])
    img = cv2.resize(img, (max(1, round(img.shape[1]*factor)), max(1, round(img.shape[0]*factor))), interpolation=cv2.INTER_AREA)
    st.caption('云端资源保护：输入图片最长边缩至1600像素，导出的深度图与处理后的图片同尺寸。')
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
if run:
    try:
        with st.spinner('正在加载模型并进行全局与局部预测…'):
            result = predict(load_model(), img)
        st.session_state['prediction'] = (image_id, result)
    except Exception as ex:
        st.error(f'预测失败：{ex}')
        st.stop()
saved = st.session_state.get('prediction')
if saved is None or saved[0] != image_id:
    st.image(rgb, caption='当前输入图片', width=480)
    st.info('点击左侧“开始深度预测”。')
    st.stop()
r = saved[1]
x,y,w,h = r['region']
original, enhanced = r['original'], r['enhanced']
lo, hi = float(original.min()), float(original.max())
old_rgb, new_rgb = colorize(original, lo, hi), colorize(enhanced, lo, hi)
marked = rgb.copy()
cv2.rectangle(marked, (x,y), (x+w-1,y+h-1), (255,55,55), max(2, min(rgb.shape[:2])//300))

st.subheader('当前图片预测结果')
a,b,c,d = st.columns(4)
a.metric('单张处理耗时', f"{r['elapsed']:.1f} ms")
b.metric('PyTorch峰值显存', f"{r['memory']:.2f} MiB" if r['memory'] is not None else 'CPU模式')
c.metric('选区宽高比例', f"{r['ratio']:.0%}")
d.metric('区域评分', f"{r['score']:.3f}")
if not r['valid']:
    st.warning('局部深度尺度对齐失败，本次已回退至原始深度预测。')
a,b,c = st.columns(3)
a.image(marked, caption='原图与自动选区', use_container_width=True)
b.image(old_rgb, caption='原始全局深度', use_container_width=True)
c.image(new_rgb, caption='V2-Direct 增强深度', use_container_width=True)
st.caption('全图统一使用原始深度的颜色范围，暖色通常表示相对较近，冷色表示相对较远。输出为相对深度，不是实际米数。')

st.subheader('局部细节放大')
old_crop = original[y:y+h,x:x+w]
new_crop = enhanced[y:y+h,x:x+w]
clo = min(float(old_crop.min()),float(new_crop.min()))
chi = max(float(old_crop.max()),float(new_crop.max()))
a0, a1 = colorize(old_crop, clo, chi), colorize(new_crop, clo, chi)
a,b,c = st.columns(3)
a.image(rgb[y:y+h,x:x+w], caption='选区原图', use_container_width=True)
b.image(a0, caption='增强前', use_container_width=True)
c.image(a1, caption='增强后', use_container_width=True)
st.caption('局部两图共用一个色标，色标范围可以与全图不同。')

st.subheader('增强前后滑块对比')
position = st.slider('分割位置（左侧增强前，右侧增强后）', 0, 100, 50)
cut = int(a0.shape[1]*position/100)
merged = a1.copy()
merged[:,:cut] = a0[:,:cut]
if 0 < cut < a0.shape[1]:
    merged[:,max(0,cut-1):min(a0.shape[1],cut+1)] = 255
st.image(merged, use_container_width=True)
st.caption('拖动滑块仅调整可视化分界，不重复执行模型推理。')

st.subheader('导出结果')
a,b = st.columns(2)
a.download_button('导出增强深度图 PNG', png_bytes(new_rgb), 'enhanced_depth.png', 'image/png')
buf = io.BytesIO()
np.save(buf, enhanced)
b.download_button('导出增强深度数值 NPY', buf.getvalue(), 'enhanced_depth.npy', 'application/octet-stream')
