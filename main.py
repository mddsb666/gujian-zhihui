# backend/main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from model_predictor import predictor
import uvicorn
import os
from datetime import datetime

app = FastAPI(
    title="古建智绘-真实AI模型后端",
    description="基于深度学习的古建筑构件识别系统API",
    version="1.0.0"
)

# 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境中应该限制为前端域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    """API根路径，返回基本信息"""
    return {
        "service": "古建智绘AI识别服务",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": predictor is not None,
        "available_classes": predictor.class_names if predictor else [],
        "model_accuracy": predictor.best_accuracy if predictor else 0.0
    }

@app.get("/health")
def health_check():
    """健康检查端点"""
    return {
        "status": "healthy" if predictor is not None else "unhealthy",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    """
    接收用户上传的图片，使用AI模型进行真实识别
    
    参数:
    - file: 上传的图片文件，支持JPG、PNG格式
    
    返回:
    - JSON格式的识别结果
    """
    # 检查预测器是否已加载
    if predictor is None:
        raise HTTPException(
            status_code=503, 
            detail="模型未加载，服务不可用"
        )
    
    # 检查文件类型
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400, 
            detail="仅支持图片文件（JPG、PNG等）"
        )
    
    try:
        # 1. 读取上传的图片
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="上传的文件为空")
        
        # 2. 检查文件大小（限制10MB）
        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="图片大小不能超过10MB")
        
        # 3. 调用预测器进行识别
        result = predictor.predict(contents)
        
        # 4. 添加元数据
        result.update({
            "timestamp": datetime.now().isoformat(),
            "filename": file.filename,
            "filesize": len(contents)
        })
        
        # 5. 返回结果
        return JSONResponse(content=result)
        
    except HTTPException:
        # 重新抛出HTTP异常
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"服务器处理请求时出错: {str(e)}"
        )

@app.get("/classes")
def get_classes():
    """获取模型支持的所有类别"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    return {
        "classes": predictor.class_names,
        "count": len(predictor.class_names)
    }

if __name__ == "__main__":
    print("正在启动古建智绘后端（真实AI模型版）...")
    print(f"服务地址: http://127.0.0.1:8000")
    print(f"API文档: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
