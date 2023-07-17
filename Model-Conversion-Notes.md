### Convert `image_resizer.pth`
Insert the convert code in the [location](https://github.com/lukas-blecher/LaTeX-OCR/blob/main/pix2tex/cli.py#L123C101-L123C101) of Latex-OCR:
```python
torch.onnx.export(
      self.image_resizer,
      t,
      f='image_resizer.onnx',
      opset_version=12,
      input_names=['input'],
      output_names=['output'],
      dynamic_axes={
          'input': {0: 'batch_size', 1: 'channel', 2:'height', 3: 'width'},
          'output': {0: 'batch_size', 1: 'output_context'}
      },
      export_params=True,
      verbose=False
  )
```

### Convert `weights.pth`
`weights.pth` is consist of two parts: encoder and decoder.

#### Convert the `encoder.onnx`:
Insert the convert code in the [location](https://github.com/lukas-blecher/LaTeX-OCR/blob/e30a5e0ed5c6457bfc112f3979047b30d25f2ebf/pix2tex/models/utils.py#L35) of Latex-OCR:
```python
torch.onnx.export(
    self.encoder,
    x,
    f='encoder.onnx',
    opset_version=11,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size', 1: 'channel', 2: 'height', 3: 'width'},
        'output': {0: 'batch_size', 1: 'output_context'},
    },
    export_params=True,
    verbose=False,
)

```

#### Convert the `decoder.onnx`:
Insert the convert code in the [location](https://github.com/lukas-blecher/LaTeX-OCR/blob/e30a5e0ed5c6457bfc112f3979047b30d25f2ebf/pix2tex/models/transformer.py#L31) of Latex-OCR:
```python
torch.onnx.export(
    self.net,
    (x, mask, context),
    f='decoder.onnx',
    opset_version=13,
    input_names=['x', 'mask', 'context'],
    output_names=['output'],
    dynamic_axes={
        'x': {0: 'batch_size', 1: 'encoded_context'},
        'output': {0: 'batch_size', 1: 'output_seq'}
    },
    export_params=True,
    verbose=False
)
```

### ⚠️ Attention:
If the model conversion is unsuccessful, try to comment out the conditional statements when building the model.