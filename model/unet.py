import torch.nn as nn
import torch

class UNet(nn.Module):
	def __init__(self, in_channels, out_channels,
				       filter_base=64, kernel=(3, 3, 3), batch_norm='bn',
					   dropout=0.3):
		super(UNet, self).__init__()
		
		self.conv1_d1 = conv_blocks(in_channels, filter_base, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv1_d2 = conv_blocks(filter_base, filter_base, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv1_d3 = conv_blocks(filter_base, filter_base, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv1_pool = conv_blocks(filter_base, filter_base, kernel, strides=(2, 2, 2), activation='linear')
		
		self.conv2_d1 = conv_blocks(filter_base, filter_base * 2, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv2_d2 = conv_blocks(filter_base * 2, filter_base * 2, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv2_d3 = conv_blocks(filter_base * 2, filter_base * 2, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv2_pool = conv_blocks(filter_base * 2, filter_base * 2, kernel, strides=(2, 2, 2), activation='linear')
		
		self.conv3_d1 = conv_blocks(filter_base * 2, filter_base * 4, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv3_d2 = conv_blocks(filter_base * 4, filter_base * 4, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv3_d3 = conv_blocks(filter_base * 4, filter_base * 4, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv3_pool = conv_blocks(filter_base * 4, filter_base * 4, kernel, strides=(2, 2, 2), activation='linear')
		
		self.conv1_bottleneck = conv_blocks(filter_base * 4, filter_base * 8, kernel, dropout=0.0,
										    batch_norm=None, activation='leaky_relu')
		self.conv2_bottleneck = conv_blocks(filter_base * 8, filter_base * 4, kernel, dropout=0.0,
										    batch_norm=None, activation='linear')

		self.deconv1 = decoder_block(filter_base * 4, filter_base * 4, dropout=0.0, batch_norm=None)
		self.conv1_u1 = conv_blocks(filter_base * 8, filter_base * 4, kernel, dropout=dropout,
							        batch_norm=batch_norm, activation='leaky_relu')
		self.conv1_u2 = conv_blocks(filter_base * 4, filter_base * 4, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation = 'leaky_relu')
		self.conv1_u3 = conv_blocks(filter_base * 4, filter_base * 4, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation = 'leaky_relu')

		self.deconv2 = decoder_block(filter_base * 4, filter_base * 2, dropout=0.0, batch_norm=None)
		self.conv2_u1 = conv_blocks(filter_base * 4, filter_base * 2, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv2_u2 = conv_blocks(filter_base * 2, filter_base * 2, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')
		self.conv2_u3 = conv_blocks(filter_base * 2, filter_base * 2, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation='leaky_relu')

		self.deconv3 = decoder_block(filter_base * 2, filter_base, dropout=0.0, batch_norm=None)
		self.conv3_u1 = conv_blocks(filter_base * 2, filter_base, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation = 'leaky_relu')
		self.conv3_u2 = conv_blocks(filter_base, filter_base, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation = 'leaky_relu')
		self.conv3_u3 = conv_blocks(filter_base, filter_base, kernel, dropout=dropout,
                                    batch_norm=batch_norm, activation = 'leaky_relu')
		
		self.conv_final = conv_blocks(filter_base, out_channels, (1, 1, 1), dropout=0.0, activation="linear",
									  batch_norm=None)

	def forward(self, x):
		out = x
		residual = []

		out = self.conv1_d1(out)
		out = self.conv1_d2(out)
		out = self.conv1_d3(out)
		
		residual.append(out)
		out = self.conv1_pool(out)
		
		out = self.conv2_d1(out)
		out = self.conv2_d2(out)
		out = self.conv2_d3(out)
		
		residual.append(out)
		out = self.conv2_pool(out)

		out = self.conv3_d1(out)
		out = self.conv3_d2(out)
		out = self.conv3_d3(out)
		
		residual.append(out)
		out = self.conv3_pool(out)

		out = self.conv1_bottleneck(out)
		out = self.conv2_bottleneck(out)
		
		out = self.deconv1(out)
		out = torch.cat([out, residual.pop()], dim=1)
		
		out = self.conv1_u1(out)
		out = self.conv1_u2(out)
		out = self.conv1_u3(out)

		out = self.deconv2(out)
		out = torch.cat([out, residual.pop()], dim=1)
		out = self.conv2_u1(out)
		out = self.conv2_u2(out)
		out = self.conv2_u3(out)

		out = self.deconv3(out)
		out = torch.cat([out, residual.pop()], dim=1)
		out = self.conv3_u1(out)
		out = self.conv3_u2(out)
		out = self.conv3_u3(out)

		out = self.conv_final(out)
		out = out + x

		return out

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


def conv_blocks(in_channels, 
				out_channels, 
	            kernel,
				batch_norm=False,
				dropout=0.0,
                activation="relu",
                strides=(1, 1, 1),
                ):
	layers = []
	padding = tuple([i // 2 for i in kernel])
	conv_layer = nn.Conv3d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel, stride=strides, padding=padding)
	conv_layer.apply(weights_init_normal)
	layers.append(conv_layer)

	if batch_norm:
		if batch_norm == 'bn':
			layers.append(nn.BatchNorm3d(out_channels))
		elif batch_norm == 'in':
			layers.append(nn.InstanceNorm3d(out_channels))
		else:
			raise NotImplementedError("Batch norm type {} not implemented".format(batch_norm))
	if dropout > 0.0:
		layers.append(nn.Dropout3d(dropout))
	if activation == 'leaky_relu':
		layers.append(nn.LeakyReLU(0.05))
	elif activation == 'relu':
		layers.append(nn.ReLU())
	elif activation == 'linear':
		pass  # Linear activation (no activation)
	return nn.Sequential(*layers)
	
def decoder_block(in_channels, 
				  out_channels, 
				  kernel=(3, 3, 3), 
				  strides=(2, 2, 2), 
				  dropout=0.5,
				  batch_norm='in'):
	layers = []
	conv_layer = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel, stride=strides, padding=(1, 1, 1), output_padding=(1, 1, 1))
	conv_layer.apply(weights_init_normal)
	layers.append(conv_layer)
	
	if batch_norm:
		if batch_norm == 'bn':
			layers.append(nn.BatchNorm3d(out_channels))
		elif batch_norm == 'in':
			layers.append(nn.InstanceNorm3d(out_channels))
		else:
			raise NotImplementedError("Batch norm type {} not implemented".format(batch_norm))
	if dropout > 0.0:
		layers.append(nn.Dropout3d(dropout))
		
	return nn.Sequential(*layers)
