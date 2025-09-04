import torch

flag = torch.cuda.is_available()
if(flag):
    print("cuda successfully run")

gpu=1
# decide which device we want to use
device = torch.device("cuda:0" if(torch.cuda.is_available() and gpu > 0) else "cpu")

print(device)
print(torch.cuda.get_device_name(0))
print(torch.rand(3,3).cuda())

# check CUDA version
cuda_version = torch.version.cuda
print("CUDA version:",cuda_version)

# check CuDNN version
cudnn_version = torch.backends.cudnn.version()
print("CuDNN version:",cudnn_version)