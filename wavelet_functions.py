import pywt
import numpy as np

#General syntax to know for understanding code:
#pywt.dwt()--> single level 1D DWT
#pywt.wavedec()--> pyramid algo for 1D DWT
#pywt.idwt()→ single level 1D IDWT
#pywt.waverec()--> pyramid algo for 1D IDWT
#pywt.dwt()→ single level 2D DWT
#pywt.wavedec2()--> pyramid algo for 2D DWT
#pywt.idwt2()→ single level 2D IDWT
#pywt.waverec2()--> pyramid algo for 2D IDWT
#mode= "periodization" performs downsampled circular convolution 

#-----------------------
#MULTILEVEL DECOMPOSITON
#-----------------------

#Purpose: 
#Perform multilevel 2D DWT decompositon using Mallat's pyramid algo.

#Significance: 
#Organizes and separates surface topography into directional detail and 
#approximation coeffecients across multiple spatial scales.


#Paramter info: 
#X: 2D surface height matrix
#wavelet: Wavelet used for decomposition (Ex:"haar")
#J:number of decomposition levels
# verbose: Boolean controlling whether approximation and
#          detail coefficients are printed. Defaults to False.

def wavelet_decomposition_2D(X,wavelet,J,verbose=False):
  coeffs= pywt.wavedec2(X,
  wavelet=wavelet,
  mode="periodization",
  level=J #J
  )
  #This is optional 
  if verbose:
    details_all=coeffs[1:]
    LL_final=coeffs[0]
  
    J=len(details_all)
    #iterate though the detail matrix 
    for j in range(J):
      level=J-j
      LH,HL, HH = details_all[j]
    
      print(f'The decomposition level is {level}')
      print("LH:",LH)
      print("HL:",HL)
      print("HH:",HH)
  
      
    print('Final approximation(LL):',LL_final)
  
  return coeffs
    
  
    
#----------------------------
#Multilevel 2D reconstruction
#----------------------------

#Purpose:
#Perform multilevel 2D IDWT to reconstruct original signal.

#Significance: 
#Allows for reconstruction of original signal.This can be applied for 
#surface generation of synthetic surfaces.

#Parameter info:
#Coeffs: List of approx. and detail coeffs from wavlet decompostion.
#Wavelet:Wavelet used for reconstruction.MUST match
#the wavelet associated with the coefficients.

def wavelet_reconstruction_2D(coeffs,wavelet):
  X_reconstructed=pywt.waverec2(coeffs,wavelet,mode="periodization")
  
  return X_reconstructed 


#--------------------------
#Multiresolutional Analysis
#--------------------------

#Purpose:
#Reconstruct the most rough approximation(A_J) by 
#keeping LL_J and setting all details coeffs to zero

#Significance:
#Can be used to look for large scale geometry. 
#Also, notice the entire inverse pyramid algo is being used not just single level. 
#Parameter Info:
#Coeffs:List of coeffs obtained from multilevel 2D wavelet decomposition. 
#Wavlet:Wavelet used for decomposition

def reconstruct_approximation_2D(coeffs,wavelet):
  
  
  new_coeffs = [coeffs[0]]
  
  detail_coeffs = coeffs[1:]
  
  J = len(detail_coeffs)
  
  for j in range(J):
    LH,HL, HH = detail_coeffs[j]
    LH_zero = np.zeros_like(LH)
    HL_zero = np.zeros_like(HL)
    HH_zero = np.zeros_like(HH)
    new_coeffs.append((LH_zero,HL_zero,HH_zero))#adding a tuple of the combined three matrices of zero matrices to solve for A
  
  A = wavelet_reconstruction_2D(new_coeffs,wavelet)
  
  return A

    
#----------------------
#details reconstruction
#----------------------

#Purpose:
#Reconstruct the detail surfaces (D_j) by retaining its LH,
#HL, and HH coeffs and setting everything else to 0. 
#(entire pyramid algo used)
#Significance:
#Can be used to investigate surgace variations at specific spatial scales. 
#This can help determine which scales contain which characteristics.

#Parameter Info:
#Coeffs:List of coeffs obtained from multilevel 2D wavelet decomposition. 
#Wavlet:Wavelet used for decomposition
def reconstruct_detail_2D(coeffs,wavelet,level):
  
  detail_coeffs = coeffs[1:]
  
  J=len(detail_coeffs)
  
  new_coeffs=[np.zeros_like(coeffs[0])]
  
  for j in range(J):
   
   if level <1 or level >J:
     raise ValueError(f'Level must be between 1 and {J}')
   
   LH,HL, HH = detail_coeffs[j]
   current_level=J-j
   
   
   
   if current_level == level:
     new_coeffs.append((LH,HL,HH))
     
  
     
   else:
      LH_zero = np.zeros_like(LH)
      HL_zero = np.zeros_like(HL)
      HH_zero = np.zeros_like(HH)
      new_coeffs.append((LH_zero,HL_zero,HH_zero))
      
  D = wavelet_reconstruction_2D(new_coeffs,wavelet)
  
  return D
#---------------------------------------
#Reconstruct Intermediate Approximations
#---------------------------------------
# Purpose:
# Reconstruct an approximation surface (A_j) at a specified
# decomposition level by progressively adding reconstructed
# detail surfaces to the coarsest approximation surface.

# Significance:
# Allows for the investigation of how forensic surface
# geometry develops as progressively finer spatial
# information is introduced. 

# Parameter information:
# coeffs: List of coefficients obtained from multilevel
#         2D wavelet decomposition.
# wavelet: Wavelet used during decomposition.
# level: Approximation level to reconstruct.
#        Must be an integer between 0 and J, inclusive.
#        Level 0 represents the complete reconstructed surface.
#        Level J represents the coarsest approximation surface.


def reconstruct_intermediate_approximation_2D(coeffs,wavelet,level):
  J=len(coeffs)-1 #same as len(detail_coeffs)
  
  if level < 0 or level >J:
    raise ValueError(f'level must range from 0 to {J}')
  
  A = reconstruct_approximation_2D(coeffs,wavelet)

  
  for j in range(J,level,-1):
    #detial component add
    
    D = reconstruct_detail_2D(coeffs,wavelet,j)
    
    
    A += D 
  
  return A
  
#----------------------------------- 
#AUTOMATED MULTIRESOLUTIONAL ANALYSIS
#-----------------------------------
# Purpose:
# Automate multiresolution analysis by reconstructing
# approximation and detail surfaces at every decomposition
# level. Returns two dictionaries containing the reconstructed
# surfaces indexed by their respective decomposition levels.

# Parameter information:
# coeffs: List of coefficients obtained from multilevel
#         2D wavelet decomposition.
# wavelet: Wavelet used during decomposition.

def multiresolution_analysis_2D(coeffs,wavelet):
  
  J = len(coeffs) - 1
  
  approximations = {}
  
  details = {}
  
  A = reconstruct_approximation_2D(coeffs,wavelet)
  
  approximations[J] = A
  
  for j in range(J,0,-1):
    D = reconstruct_detail_2D(coeffs,wavelet,j)
    details[j]=D
    A = A + D
    approximations[j-1] = A
    
  return approximations, details 



