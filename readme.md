# AI扩散生图基础工具整理

本工具集没有总结可用pip命令安装的工具，如：
1. 关于通用的扩散模型工具，可以使用 Ultralytics 的 Ultralytics 库。
https://github.com/ultralytics/ultralytics
2. 关于ControlNet的工具，可以使用 ControlNet-aux。
https://github.com/huggingface/controlnet_aux/tree/master

## 模型下载
通过百度网盘分享的文件：checkpoints
链接: https://pan.baidu.com/s/1u3mef1ugltYZWy7zSA3rMA?pwd=pea4 提取码: pea4 


## 工具列表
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
