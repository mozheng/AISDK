# AI扩散生图基础工具整理

本工具集没有总结可用pip命令安装的工具，如：
1. 关于通用的扩散模型工具，可以使用 Ultralytics 的 Ultralytics 库。
https://github.com/ultralytics/ultralytics
2. 关于ControlNet的工具，可以使用 ControlNet-aux。
https://github.com/huggingface/controlnet_aux/tree/master

## 模型下载
通过百度网盘分享的文件：checkpoints
链接: https://pan.baidu.com/s/1u3mef1ugltYZWy7zSA3rMA?pwd=pea4 提取码: pea4 


## 人物工具列表
### 人脸相关工具：fashfusion
- inswapper换脸：，face_swap
- GFPGAN人脸增强：face_enhancer
- yolo8人脸检测： yolo8face
### dwpose人体姿态估计：dwpose
### sam2通用语义分割：sam2
需要安装Github SAM2。官方代码的确有点特性。
### groundingdino通用目标检测：groundingdino
也可以用更新的通用图像检测算法：florence2
### WD14 图像标签器：wd14tagger

### 人脸朝向检测：headpose
sixd360的模型。代码单独提取出来了。


## 文本工具相关
### 数字盲水印模型
商业化盲水印神器：https://github.com/guofei9987/blind_watermark
基于频域的数字盲水印技术是一种通过将水印信息嵌入到图像的频率域中来实现版权保护和内容认证的技术。以下是其核心要点：
- ‌频域转换‌：通过傅里叶变换（DFT）、离散余弦变换（DCT）或离散小波变换（DWT）将图像从空域转换到频域‌12。
- ‌水印嵌入‌：将水印信息（如二进制数据、文本或图像）嵌入到频域的中高频系数中，利用人类视觉对高频不敏感的特性实现不可见性‌1。
- ‌鲁棒性设计‌：通过调整系数关系（如DCT系数的相对大小）或结合奇异值分解（SVD）增强抗攻击能力，抵抗压缩、裁剪、噪声等常见处理‌

### 