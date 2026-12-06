from torchvision.models import googlenet, GoogLeNet_Weights

def build():
    model = googlenet(weights=GoogLeNet_Weights.DEFAULT)
    model.requires_grad_(False)
    return model.eval()
