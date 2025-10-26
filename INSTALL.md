# 依赖安装说明

本项目提供了多种安装依赖的方式，您可以根据自己的情况选择。

## 方法一：使用安装脚本（推荐）

### Windows用户
在PowerShell中运行：
```powershell
.\install.ps1
```

脚本会引导您选择镜像源并自动完成安装。

### Linux/Mac用户
在终端中运行：
```bash
chmod +x install.sh
./install.sh
```

## 方法二：手动指定镜像源

### 清华源（推荐）
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 阿里源
```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

### 中科大源
```bash
pip install -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple/
```

### 豆瓣源
```bash
pip install -r requirements.txt -i https://pypi.douban.com/simple/
```

## 方法三：永久配置镜像源

如果您希望以后所有的pip安装都使用国内镜像源，可以永久配置：

### 配置清华源（推荐）
```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### 配置阿里源
```bash
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
```

配置后，直接运行以下命令即可：
```bash
pip install -r requirements.txt
```

## 方法四：使用国内源配置文件

创建或编辑 `pip.ini`（Windows）或 `pip.conf`（Linux/Mac）：

### Windows
文件位置：`C:\Users\<用户名>\AppData\Roaming\pip\pip.ini`

```ini
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
[install]
trusted-host = pypi.tuna.tsinghua.edu.cn
```

### Linux/Mac
文件位置：`~/.pip/pip.conf`

```ini
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
[install]
trusted-host = pypi.tuna.tsinghua.edu.cn
```

## 常见问题

### 1. SSL证书错误
如果遇到SSL证书问题，可以添加 `--trusted-host` 参数：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

### 2. 权限错误
如果遇到权限问题，可以使用 `--user` 参数安装到用户目录：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --user
```

### 3. 超时错误
可以增加超时时间：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --default-timeout=100
```

### 4. 查看当前配置
```bash
pip config list
```

### 5. 恢复默认源
```bash
pip config unset global.index-url
```

## 镜像源速度对比

一般情况下速度排序（仅供参考，实际速度因地区和时间而异）：
1. 清华源 ⭐⭐⭐⭐⭐
2. 阿里源 ⭐⭐⭐⭐
3. 中科大源 ⭐⭐⭐⭐
4. 豆瓣源 ⭐⭐⭐

## 推荐配置

对于中国大陆用户，推荐使用**清华源**，既稳定又快速。

快速配置命令：
```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install -r requirements.txt
```
