import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
# from model.generator.abnet2 import ABNet
from all_nets_make_label.ABNet.model.generator.abnet import ABNet
from all_nets_make_label.MyFasNet.model.FaSNet import FaSNet_origin,FaSNet_TAC
from all_nets_make_label.MyMcNet.src.model.mc_net import McNet
from all_nets_make_label.MyMcNet.src import *
from pesq import pesq
from pystoi import stoi
from joblib import Parallel, delayed
from pathlib import Path
import soundfile as sf
import random
from fast_bss_eval import si_sdr
import yaml
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from scipy.special import softmax 


 
# from .generator import ABNet  
from .selector import selector
from .calculate_mos import calculate_mos



class Model(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.n_fft = config['model_config']['n_fft']
        self.n_freqs = self.n_fft // 2 + 1
        self.hop_length = config['model_config']['hop_length']
        self.compress_factor = config['model_config']['compress_factor']
        self.selector=selector(**config['selector_config'])
        self.net_name=config['net_name']
        
        self.current_traning_step = -1
        self.loadckpt()
        self.ref_len=config['ref_len']
        




    
    def forward(self, src):
        batch_size, num_mics, time_length = src.size()
        src = src.reshape(batch_size*num_mics, time_length)
        src_spec = self.power_compress(self.apply_stft(src))  # (B*C, T, F)
        #输入选择网络为幅度谱
        src_mag = src_spec.abs()
        src_mag_reshape=src_mag.unflatten(0,(batch_size,num_mics))  # (B, C, T, F)
        utility = self.selector(src_mag_reshape)  # (B, C)
        return utility

    def training_step(self, batch, batch_idx):
        src, tgt, length, name= batch
        channels = random.randint(2, src.size(1))
        src = src[:, :channels]
        utility=self.forward(src)
        pesq_array=np.zeros((src.shape[0],src.shape[1]))
        for i in range(src.shape[0]):
            src_every_batch=src[i:(i+1),:,:]
            for j in range(src.shape[1]):
                src_test=src_every_batch.clone()
                tgt_test=tgt[i:(i+1),j:(j+1),:]
                temp=src_test[:,0:1,:]
                src_test[:,0:1,:]=src_test[:,j:j+1,:]
                src_test[:,j:j+1,:]=temp
                ref,hat=self.net_process(tgt_test,src_test)
                try:
                    pesq_score = pesq(16000, ref, hat, 'wb')
                except Exception as e:
                    print(f"PESQ 计算出错: {e}")
                    pesq_score = 0.0
                pesq_array[i,j]=pesq_score
        max_index=torch.tensor(np.argmax(pesq_array,axis=1)).to(utility.device)
        ce_loss = F.cross_entropy(utility, max_index.to(utility.device))
        self.log('ce_loss', ce_loss.detach())
        self.current_traning_step += 1
        return ce_loss

    def validation_step(self, batch, batch_idx):
        src, tgt, length, name= batch
        self.test_channel_num=self.config['test_val_channel_num']
        src=src[:, :self.test_channel_num]
        tgt=tgt[:, :self.test_channel_num]
        utility=self.forward(src) #(B,C)
        pesq_array=np.zeros((src.shape[0],src.shape[1]))
        for i in range(src.shape[0]):
            src_every_batch=src[i:(i+1),:,:]
            for j in range(src.shape[1]):
                src_test=src_every_batch.clone()
                tgt_test=tgt[i:(i+1),j:(j+1),:]
                temp=src_test[:,0:1,:]
                src_test[:,0:1,:]=src_test[:,j:j+1,:]
                src_test[:,j:j+1,:]=temp
                ref,hat=self.net_process(tgt_test,src_test)
                try:
                    pesq_score = pesq(16000, ref, hat, 'wb')
                except Exception as e:
                    print(f"PESQ 计算出错: {e}")
                    pesq_score = 0.0
                
                pesq_array[i,j]=pesq_score
        max_index=np.argmax(np.array(utility.cpu()),axis=1)
        all_pesq=np.zeros((src.shape[0]))
        for i in range(src.shape[0]):
            index=max_index[i]
            all_pesq[i]=pesq_array[i,index]
        pesq_val=np.mean(all_pesq)
        self.log('pesq',pesq_val)
            
        return 0
        
    def on_validation_epoch_end(self,):
    # save ckpt when validation epoch finished
        if not self.trainer.sanity_checking:
            epoch = self.current_epoch
            step = self.current_traning_step
            pesq = self.trainer.callback_metrics['pesq']
            ckpt_name = f'epoch={epoch}-step={step}-pesq={pesq:.2f}.ckpt'
            self.trainer.save_checkpoint(self.config['ckpt_dir'] / ckpt_name)


       
    

    def test_step2(self, batch, batch_idx):
        self.test_net_name=self.config['test_net_name']
        self.test_channel_num=self.config['test_val_channel_num']
        types=self.config['test_type']  ##up_bound,nearest,based,proposed
        self.test_loadckpt()
        src, tgt, length, name= batch
        src=src[:, :self.test_channel_num]
        tgt=tgt[:, :self.test_channel_num]
        if batch_idx==0:
            print(f'{self.test_net_name}_{types}_{self.test_channel_num}_{self.ref_len}')
        
        if types=='proposed':
            if src.size(2)>=self.ref_len:
                src1=src[:,:,:self.ref_len]
            else:
                src1=src
            utility=self.forward(src1) #(B,C)
            max_index=np.argmax(np.array(utility.cpu()),axis=1)

        elif types=='nearest' :       
            names='/disk3/hyyan/dataset/ad_hoc/test/yaml/'+name[0]+'.yaml'
            with open(names, 'r') as file:
                data = yaml.load(file, Loader=yaml.FullLoader)
            # src = src[:, :6]
            mics_loc=np.array(data['mics_loc'])[:self.test_channel_num,:]
            speech_loc=np.array(data['speech_loc'])
            distances = np.linalg.norm(mics_loc - speech_loc, axis=1)
            max_index = np.argmin(distances)
            a=max_index
            max_index=[]
            max_index.append(a)
        elif types=='based':
            a=1
            max_index=[]
            max_index.append(a)
        
        elif types=='up_bound':
            pesq_array=np.zeros((src.shape[0],src.shape[1]))
            for i in range(src.shape[0]):
                src_every_batch=src[i:(i+1),:,:]
                for j in range(src.shape[1]):
                    src_test=src_every_batch.clone()
                    tgt_test=tgt[i:(i+1),j:(j+1),:]
                    temp=src_test[:,0:1,:]
                    src_test[:,0:1,:]=src_test[:,j:j+1,:]
                    src_test[:,j:j+1,:]=temp
                    ref,hat=self.test_net_process(tgt_test,src_test)
                    pesq_score = pesq(16000, ref, hat, 'wb')
                    pesq_array[i,j]=np.array(pesq_score)
            max_index=np.argmax(pesq_array,axis=1) #(B,)

        else:
            print("types error!")
        
        for i in range(src.shape[0]): #for batch 测试只有一个batch
            src_every_batch=src[i:(i+1),:,:]
            src_test=src_every_batch.clone()
            tgt_test=tgt[i:(i+1),max_index[i]:(max_index[i]+1),:]    
            temp=src_test[:,0:1,:]
            src_test[:,0:1,:]=src_test[:,max_index[i]:(max_index[i]+1),:]
            src_test[:,max_index[i]:max_index[i]+1,:]=temp
            ref,hat=self.test_net_process(tgt_test,src_test)
            pesq_score, stoi_score, csig, cbak, covl, ssnr = calculate_mos(ref, hat, 16000)
        '''
        #测试up_bound
        pesq_array=np.zeros((src.shape[0],src.shape[1]))
        for i in range(src.shape[0]):
            src_every_batch=src[i:(i+1),:,:]
            for j in range(src.shape[1]):
                src_test=src_every_batch.clone()
                tgt_test=tgt[i:(i+1),j:(j+1),:]
                temp=src_test[:,0:1,:]
                src_test[:,0:1,:]=src_test[:,j:j+1,:]
                src_test[:,j:j+1,:]=temp
                ref,hat=self.test_net_process(tgt_test,src_test)
                pesq_score = pesq(16000, ref, hat, 'wb')
                pesq_array[i,j]=np.array(pesq_score)
        max_index=np.argmax(pesq_array,axis=1) #(B,)
        for i in range(src.shape[0]): #for batch 测试只有一个batch
            src_every_batch=src[i:(i+1),:,:]
            src_test=src_every_batch.clone()
            tgt_test=tgt[i:(i+1),max_index[i]:(max_index[i]+1),:]    
            temp=src_test[:,0:1,:]
            src_test[:,0:1,:]=src_test[:,max_index[i]:(max_index[i]+1),:]
            src_test[:,max_index[i]:max_index[i]+1,:]=temp
            ref,hat=self.test_net_process(tgt_test,src_test)
            pesq_score, stoi_score, csig, cbak, covl, ssnr = calculate_mos(ref, hat, 16000)
        types='up_bound'
        '''


        self.log_dict(
            {f'{self.test_net_name}_test_pesq_{types}_{self.test_channel_num}_{self.ref_len}': pesq_score, 
             f'{self.test_net_name}_test_stoi_{types}_{self.test_channel_num}': stoi_score, 
             f'{self.test_net_name}_test_csig_{types}_{self.test_channel_num}': csig,
             f'{self.test_net_name}_test_cbak_{types}_{self.test_channel_num}': cbak,
             f'{self.test_net_name}_test_covl_{types}_{self.test_channel_num}': covl,
             f'{self.test_net_name}_test_ssnr_{types}_{self.test_channel_num}': ssnr}, 
            on_step=False, on_epoch=True,
        )



    def test_step(self, batch, batch_idx):
        self.test_net_name=self.config['test_net_name']
        self.test_channel_num=12
        types=self.config['test_type']  ##up_bound,nearest,based,proposed
        self.test_loadckpt()
        src, tgt, length, name= batch
        src=src[:, :self.test_channel_num]
        tgt=tgt[:, :self.test_channel_num]
        if batch_idx==0:
            print(f'{self.test_net_name}_{types}_{self.test_channel_num}_{self.ref_len}')
        
        
        if src.size(2)>=64000:
            src1=src[:,:,:64000]
        else:
            src1=src
        utility=self.forward(src1) #(B,C)
        utility=np.array(utility.cpu())[0]
        max_index=int(np.argmax(utility))

             
        names='/disk3/hyyan/dataset/ad_hoc/test/yaml/'+name[0]+'.yaml'
        with open(names, 'r') as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
        # src = src[:, :6]
        mics_loc=data['mics_loc']
        speech_loc=data['speech_loc']
        room_size=data['room_size']  
        noises_loc=data['noises_loc']



        fig = plt.figure(figsize=(10, 10))
        ax1 = fig.add_subplot(111, projection='3d')
        fig.subplots_adjust(left=0.1, right=0.9, bottom=0.1, top=0.9)

        # 设置坐标轴范围和标签
        ax1.set_xlim([0, room_size[0]])
        ax1.set_ylim([0, room_size[1]])
        ax1.set_zlim([0, room_size[2]])
        ax1.set_xlabel('X axis', fontsize=18, labelpad=10)
        ax1.set_ylabel('Y axis', fontsize=18, labelpad=10)
        ax1.set_zlabel('Z axis', fontsize=18, labelpad=10, rotation=90)
        ax1.tick_params(axis='both', which='major', labelsize=18)
        ax1.tick_params(axis='z', which='major', labelsize=18, pad=5)

        # ax1.set_zticks([])
        # ax1.set_zticklabels([])



        # 绘制点
        for idx, mic_loc in enumerate(mics_loc):
            ax1.scatter(mic_loc[0], mic_loc[1], mic_loc[2], c='w', edgecolors='k', marker='o', s=25)
            ax1.text(mic_loc[0]+0.05, mic_loc[1]+0.05, mic_loc[2]+0.05, str(idx + 1), color='black', fontsize=16)

        ax1.scatter(mics_loc[max_index][0], mics_loc[max_index][1], mics_loc[max_index][2], c='b', marker='o', s=25, label='Selected')
        ax1.scatter(speech_loc[0][0], speech_loc[0][1], speech_loc[0][2], c='g', marker='*', s=130, label='Source')
        ax1.scatter(noises_loc[0][0], noises_loc[0][1], noises_loc[0][2], c='r', marker='o', s=90, label='Noise')

        # 图例放在左上角
        ax1.legend(loc='upper right', bbox_to_anchor=(0.9, 0.82), fancybox=True, shadow=True, fontsize=12)

        # 保存图像
        plt.savefig(f"picture_2/3D_visualization{batch_idx}.svg", format="svg")
        plt.savefig(f'picture_2/3D_visualization{batch_idx}.png', dpi=300)
        plt.close()


        fig = plt.figure(figsize=(15, 7))
        ax2 = fig.add_subplot(111)
        # utility = 1 / (1 + np.exp(-utility))
        utility = softmax(utility)
        print(utility)
        ax2.bar(range(1, len(utility) + 1), utility)
        ax2.set_xticks(range(1, len(utility) + 1)) 
        ax2.spines['right'].set_visible(False)
        ax2.spines['top'].set_visible(False)

        # for i, val in enumerate(utility):
        #     ax2.text(i + 1, val + 0.02, str(i + 1), ha='center', fontsize=12)

        ax2.set_xlabel('Microphone Index', fontsize=24)
        ax2.set_ylabel('Probability', fontsize=24)
        ax2.tick_params(axis='both', labelsize=24) 
        
        plt.savefig(f"picture_2/stem_plot{batch_idx}.svg", format="svg")
        plt.savefig(f'picture_2/stem_plot{batch_idx}.png', dpi=300)
        plt.close()

    
    

    def on_save_checkpoint(self, ckpt):
        ckpt['current_traning_step'] = self.current_traning_step
    
    def on_load_checkpoint(self, ckpt):
        self.current_traning_step = ckpt['current_traning_step']

    def configure_optimizers(self):
        g_opt = torch.optim.AdamW(self.parameters(), **self.config['g_opt'])
        
        g_sch = {
            'scheduler': torch.optim.lr_scheduler.StepLR(g_opt, **self.config['g_sch']), 
            'interval': 'epoch',
            'frequency': 1,
        }
    

        return  {
            'optimizer': g_opt,
            'lr_scheduler': g_sch
        }
    
    

    @staticmethod
    def pesq_loss(clean, noisy, sr=16000):
        try:
            pesq_score = pesq(sr, clean, noisy, "wb")
        except:
            # error can happen due to silent period
            pesq_score = -1
        return pesq_score
    
    def batch_pesq(self, clean, noisy):
        pesq_score = Parallel(n_jobs=min(4, len(clean)))(
            delayed(self.pesq_loss)(c, n) for c, n in zip(clean, noisy)
        )
        pesq_score = np.array(pesq_score)
        if -1 in pesq_score:
            return None, None
        scaled_score = (pesq_score - 1) / 3.5
        scaled_score = np.clip(scaled_score, 0, 1)
        return torch.FloatTensor(pesq_score), torch.FloatTensor(scaled_score)
    def apply_stft(self, x, return_complex=True):
        # x:(B,T)
        assert x.ndim == 2
        spec = torch.stft(
            x,
            self.n_fft,
            self.hop_length,
            window=torch.hann_window(self.n_fft).to(x.device),
            onesided=True,
            return_complex=return_complex,
        ).transpose(1, 2)  # (B,T,F)
        return spec

    def apply_istft(self, x, length=None):
        # x:(B,T,F)
        assert x.ndim == 3
        x = x.transpose(1, 2)  # (B,F,T)
        audio = torch.istft(
            x,
            self.n_fft,
            self.hop_length,
            window=torch.hann_window(self.n_fft).to(x.device),
            onesided=True,
            length=length,
            return_complex=False
        )  # (B,T)
        return audio

    def power_compress(self, x):
        # x:(B,T,F)
        mag = torch.abs(x) ** self.compress_factor
        phase = torch.angle(x)
        return torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))

    def power_uncompress(self, x):
        # x:(B,T,F)
        mag = torch.abs(x) ** (1.0 / self.compress_factor)
        phase = torch.angle(x)
        return torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
    def loadckpt(self):
        device = torch.device(f'cuda:{self.config["devices"][0]}' if torch.cuda.is_available() else 'cpu')
        if self.net_name=='Mcnet':
            freq = RNN_FC(**self.config['MCnet_config']['freq']['init_args'])
            narr=RNN_FC( **self.config['MCnet_config']['narr']['init_args'])
            sub=RNN_FC( **self.config['MCnet_config']['sub']['init_args'])
            full=RNN_FC(**self.config['MCnet_config']['full']['init_args'])
            self.config['MCnet_config']['io']['init_args']['loss_func'] = stft_y_mse
            io=cIRMIO(**self.config['MCnet_config']['io']['init_args'])
            self.model=McNet(
                    io,
                    freq,
                    narr,
                    sub,
                    full,
                    self.config['MCnet_config']['order'],
                    self.config['MCnet_config']['sub_freqs'],
                    self.config['MCnet_config']['look_past_and_ahead'],
                )
            McNet_ckpt_path=self.config['McNet_ckpt_path']
            McNet_ckpt = torch.load(McNet_ckpt_path,map_location=device)
            self.model.load_state_dict(McNet_ckpt['state_dict'])
            
        elif self.net_name=='ABnet':
            self.model = ABNet(**self.config['ABNET_config'])
            ABNet_ckpt_path=self.config['ABNet_ckpt_path']
            ABNet_ckpt = torch.load(ABNet_ckpt_path)
            filtered_state_dict = {key.replace('generator.', ''): value
                       for key, value in ABNet_ckpt['state_dict'].items()
                       if key.startswith('generator.')}

            self.model.load_state_dict(filtered_state_dict)     
        elif self.net_name=='Fasnet_TAC':
            self.model=FaSNet_TAC(**self.config['FasNet_FasNet_TAC_config'])
            FaSNet_TAC_ckpt_path=self.config['FaSNet_TAC_ckpt_path']
            FaSNet_TAC_ckpt=torch.load(FaSNet_TAC_ckpt_path,map_location=device)
            filtered_state_dict = {key.replace('model.', ''): value
                    for key, value in FaSNet_TAC_ckpt['state_dict'].items()
                    if key.startswith('model.')}
            self.model.load_state_dict(filtered_state_dict)
        elif self.net_name=='Fasnet':
            FaSNet_ckpt_path=self.config['FaSNet_ckpt_path']
            FaSNet_ckpt = torch.load(FaSNet_ckpt_path,map_location=device)
            self.model=FaSNet_origin(**self.config['FasNet_FasNet_TAC_config'])
            filtered_state_dict = {key.replace('model.', ''): value
                        for key, value in FaSNet_ckpt['state_dict'].items()
                        if key.startswith('model.')}
            self.model.load_state_dict(filtered_state_dict)
        else:
            print('model name error!')
        
        for param in self.model.parameters():
            param.requires_grad = False
        
        return 0
    
    def test_loadckpt(self):
        device = torch.device(f'cuda:{self.config["devices"][0]}' if torch.cuda.is_available() else 'cpu')
        if self.test_net_name=='Mcnet':
            freq = RNN_FC(**self.config['MCnet_config']['freq']['init_args']).to(device)
            narr=RNN_FC( **self.config['MCnet_config']['narr']['init_args']).to(device)
            sub=RNN_FC( **self.config['MCnet_config']['sub']['init_args']).to(device)
            full=RNN_FC(**self.config['MCnet_config']['full']['init_args']).to(device)
            self.config['MCnet_config']['io']['init_args']['loss_func'] = stft_y_mse
            io=cIRMIO(**self.config['MCnet_config']['io']['init_args']).to(device)
            self.model=McNet(
                    io,
                    freq,
                    narr,
                    sub,
                    full,
                    self.config['MCnet_config']['order'],
                    self.config['MCnet_config']['sub_freqs'],
                    self.config['MCnet_config']['look_past_and_ahead'],
                ).to(device)
            McNet_ckpt_path=self.config['McNet_ckpt_path']
            McNet_ckpt = torch.load(McNet_ckpt_path,map_location=device)
            self.model.load_state_dict(McNet_ckpt['state_dict'])
            
        elif self.test_net_name=='ABnet':
            self.model = ABNet(**self.config['ABNET_config']).to(device)
            ABNet_ckpt_path=self.config['ABNet_ckpt_path']
            ABNet_ckpt = torch.load(ABNet_ckpt_path)
            filtered_state_dict = {key.replace('generator.', ''): value
                       for key, value in ABNet_ckpt['state_dict'].items()
                       if key.startswith('generator.')}

            self.model.load_state_dict(filtered_state_dict)     
        elif self.test_net_name=='Fasnet_TAC':
            self.model=FaSNet_TAC(**self.config['FasNet_FasNet_TAC_config']).to(device)
            FaSNet_TAC_ckpt_path=self.config['FaSNet_TAC_ckpt_path']
            FaSNet_TAC_ckpt=torch.load(FaSNet_TAC_ckpt_path,map_location=device)
            filtered_state_dict = {key.replace('model.', ''): value
                    for key, value in FaSNet_TAC_ckpt['state_dict'].items()
                    if key.startswith('model.')}
            self.model.load_state_dict(filtered_state_dict)
        elif self.test_net_name=='Fasnet':
            FaSNet_ckpt_path=self.config['FaSNet_ckpt_path']
            FaSNet_ckpt = torch.load(FaSNet_ckpt_path,map_location=device)
            self.model=FaSNet_origin(**self.config['FasNet_FasNet_TAC_config']).to(device)
            filtered_state_dict = {key.replace('model.', ''): value
                        for key, value in FaSNet_ckpt['state_dict'].items()
                        if key.startswith('model.')}
            self.model.load_state_dict(filtered_state_dict)
        else:
            print('model name error!')
        
        for param in self.model.parameters():
            param.requires_grad = False
        
        return 0
   
    def net_process(self,tgt_test,src_test):
        if self.net_name=='Mcnet':
            hat,tgt=self.model.make_label(src_test,tgt_test.squeeze(1))
            hat = hat.squeeze(0).cpu().numpy()
            tgt = tgt.squeeze(0).cpu().numpy()
        elif self.net_name=='ABnet':
            ABNet_o = self.model(src_test, tgt_test.squeeze(0))
            tgt=ABNet_o["tgt"].squeeze(0).cpu().numpy()
            hat=ABNet_o["est"].squeeze(0).cpu().numpy()
        elif self.net_name=='Fasnet_TAC':
            hat=self.model(src_test).squeeze().cpu().numpy()
            tgt=tgt_test.squeeze().cpu().numpy()
        elif self.net_name=='Fasnet':
            hat=self.model(src_test).squeeze().cpu().numpy()
            tgt=tgt_test.squeeze().cpu().numpy()
        else:
            print('model name error!')
        return tgt,hat
    def test_net_process(self,tgt_test,src_test):
        if self.test_net_name=='Mcnet':
            hat,tgt=self.model.make_label(src_test,tgt_test.squeeze(1))
            hat = hat.squeeze(0).cpu().numpy()
            tgt = tgt.squeeze(0).cpu().numpy()
        elif self.test_net_name=='ABnet':
            ABNet_o = self.model(src_test, tgt_test.squeeze(0))
            tgt=ABNet_o["tgt"].squeeze(0).cpu().numpy()
            hat=ABNet_o["est"].squeeze(0).cpu().numpy()
        elif self.test_net_name=='Fasnet_TAC':
            hat=self.model(src_test).squeeze().cpu().numpy()
            tgt=tgt_test.squeeze().cpu().numpy()
        elif self.test_net_name=='Fasnet':
            hat=self.model(src_test).squeeze().cpu().numpy()
            tgt=tgt_test.squeeze().cpu().numpy()
        else:
            print('model name error!')
        return tgt,hat

    



