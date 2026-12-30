import numpy as np
import numpy as np
import pyvista as pv
import verity_x3p

from forensic3d.x3p import( 
  load_x3p, 
  show_metadata,
  plot_x3p
)

from forensic3d.wavelet_functions import(
    wavelet_decomposition_2D,
    wavelet_reconstruction_2D,
    multiresolution_analysis_2D
  
)


file_path = "/Library/Frameworks/R.framework/Versions/4.5-arm64/Resources/library/x3pr/extdata/glock.x3p"

#inpect surface function
#Purpose:


def inspect_surface(file_path):
  surface = load_x3p(file_path)
  surface_matrix= surface.data
  
  print("THE SURFACE HAS THE FOLLOWING CHARACTERISTICS:")
  
  minimum=np.min(surface_matrix)
  
  print("The minimum height is",minimum)

  maximum=np.max(surface_matrix)
  print("The maximim height is",maximum)

  nan_count=np.isnan(surface_matrix).sum()
  print("The amount of nan values are:",nan_count)
  infi_count=np.sum(np.isinf(surface_matrix))
  print("The amount of infinite numbers are:",infi_count)
 
  print("The dimensions are:",surface_matrix.shape)
  print("The data type is:", surface_matrix.dtype)
  return surface
  
surface=inspect_surface(file_path)
surface_matrix=surface.data
surface.data
show_metadata(surface)
 

#Determine compatible decompostion levels:
#Purpose: Find the maximum decomposition level for the surface.
#There are two different maximums to consider-->
#1)The dimension-based limit imposed by downsampling 
#2)The filter based limit (recommended) due to filter length of the wavelet.

#Significance:Although the specific amount of decompositons
#performed is based on the situation, you need to be aware of 
#where the limits are. 

#Parameter info:
#Surface_matrix: 2D height matrix obtained through inspect_surface()
#wavelet: Type of wavlet filter being used

def max_decomposition_level(surface_matrix,wavelet):
  
  #FILTER BASED MAXIMUM
  filter_max=pywt.dwtn_max_level(surface_matrix.shape,wavelet)
 
  #Dimension based limit:
  M, N =surface_matrix.shape
  
  if M==0 or N==0:
    raise ValueError("Surface matrix must not be empty")
  
  J = 0 
  
  #We need to avoid odd sized intermediate dimensions
  while (M % 2 ==0) and (N % 2 ==0):
    M=(M//2)
    N=(N//2)
    J+=1
  max_J=min(filter_max,J)
  print("The filter limit is:",filter_max)
  print("The dimension limit is:",J)
  print("As a result, the maximum here is:",max_J)
  
  return(max_J)

max_decomposition_level(surface_matrix,"haar")
max_decomposition_level(surface_matrix,"db8")


coeffs = wavelet_decomposition_2D(surface_matrix, "haar", 4)

#WAVELET DECOMP
#At the end of decomp: LL_J, {LH_j,HL_j,HH_j} (for all j)

def verify_organization(coeffs,surface_matrix):
  total_original=surface_matrix.size
  J=len(coeffs)-1
  print("J:",J)
  LL_J=coeffs[0]
  LL_J_dim=LL_J.shape
  print("the final approximation matrix shape is:",LL_J_dim)
  total_coeffs =LL_J.size
  detail_coeffs = coeffs[1:]
  for j in range(J):
     LH,HL, HH = detail_coeffs[j]
     level= J-j
     print(f"LH at level {level}:",LH.shape)
     print(f"HL at level {level}:",HL.shape)
     print(f"HH at level {level}:",HH.shape)
     level_coeffs=LH.size+HL.size+HH.size
     total_coeffs += level_coeffs
  
  print("The total number of coefficients(analyzed) is:",total_coeffs)
  print("The total number of coefficients(original) is:",total_original)
  
  verify= np.equal(total_coeffs,total_original)
  
  return verify

verify_organization(coeffs,surface_matrix)

#Reconstruct approximation and detail surfaces using 
#function from wavelet_functions.py


approximations, details=multiresolution_analysis_2D(coeffs,"haar")
approximations 


#Verify that the signals have the correct dimensions:same as the original signal

def verify_reconstruct_dimensions(approximations,details,surface_matrix):

  original_dim=surface_matrix.shape
  
  print("the original surface is:",original_dim)
  
  #iterate through the dictionary for sizes of coeff matrices

  print("FOR THE APPROXIMATIONS")
  verify= True
  for level, A in approximations.items():
    print(f'Dimensions at level {level}:', A.shape)
    if A.shape != original_dim:
      verify = False
    
  print("FOR THE DETAILS")
  for level, D in details.items():
    print(f'Dimensions at level {level}:', D.shape)
    if D.shape != original_dim:
      verify = False
  
  return verify

verify_reconstruct_dimensions(approximations,details,surface_matrix)

#Verify complete reconstruction accuracy
#Mathematically, X=A_0 and Error in reconstruction = X-A_O
#It is important to realize that a nonzero error can also be from
#floating point rounding error. 
def reconstruction_error(original, reconstructed):
  
  if original.shape != reconstructed.shape:
    raise ValueError("Matrix dimensions must match")
  
  E=original-reconstructed
  #Each element represents reconstruction error at that specific point
  
  
  #Maximum abs. error:Largest reconstruction error at each height
  E_max= np.max(np.abs(E))
  print("The max abs error(in m) is:",E_max)
  
  #Mean abs error (MAE): Average magnitude of the reconstruction error
  MAE=np.mean(np.abs(E))
  print("THE MAE(in m) is:",MAE)
  
  #Root mean squared error:Places greater focus on the larger reconstruction errors
  RMSE=np.sqrt(np.mean((E**2)))
  print("The RMSE(in m) is:",RMSE)
  
  return {
    "max_abs_error": E_max,
    "MAE": MAE,
    "RMSE": RMSE
  }
  
errors = reconstruction_error(surface_matrix, approximations[0])

errors["RMSE"]
  
  
  


#Verify Additive reconstruction
# X= A_J+ np.sum(D_j)

def verify_additive_reconstruction(approximations,details,surface_matrix,tolerance):
  J = len(details)
  X_reconstructed=approximations[J].copy() #create copy to avoid altering original

  for level,D in details.items():
    X_reconstructed+=D
  
  errors = reconstruction_error(surface_matrix,  X_reconstructed)
  verify = errors["max_abs_error"] <= tolerance
  
  return verify

verify_additive_reconstruction(approximations, details, surface_matrix, tolerance=1e-18)

#Verify Intermediate reconstruction. Meaning for each level the following is true:
#A_j-1=A_j+D_j
#Here there is 0 error since we are comparing it against itself
def verify_intermediate_reconstruction(approximations,details,tolerance):
  J=len(details)
  verify= True
  for j in range(J,0,-1):
    print(f'Reconstriction at level {j}')
    
    A= approximations[j]+details[j]
    
    errors = reconstruction_error(approximations[j-1],  A)
    
    if not (errors["max_abs_error"] <= tolerance):
      verify=False

  return verify

verify_intermediate_reconstruction(approximations,details,tolerance=1e-18)


#Visualize reconstructed surfaces

# Original surface
plot_x3p(surface)

# Coarsest approximation
plot_x3p(
    surface,
    height_matrix=approximations[4],
    title="Level 4 Approximation",
    cmap="viridis"
)

# Finest detail surface
plot_x3p(surface, height_matrix=details[1])

plot_x3p(
    surface,
    height_matrix=details[1],
    title="Level 1 Detail",
    cmap="coolwarm"
)

#COLOR MAP LIMITS FOR APPROXIMATIONS AND DETAILS

approx_clim = (surface_matrix.min(), surface_matrix.max())

#Purpose: Calculate symmetric color limits when evaluating detail surfaces
def detail_color_limit(details):

  details_max=[]
  
  for level, D in details.items():
    details_max.append(np.max(np.abs(D)))
    print(f"Maximum absolute height at level {level}:",
          details_max[-1])
  
  C=np.max(details_max)
  detail_clim=(-C, C)
  

  
  return detail_clim

detail_clim= detail_color_limit(details)
print(detail_clim)
  
plot_x3p(
    surface,
    height_matrix=details[1],
    title="Level 1 Detail",
    cmap="coolwarm",
    clim=detail_clim
) 
  
#Visualize approximation surfaces systematically using functions 

#Purpose: Systematically visualize multiple decomposition levels

def visualize_levels(surface,matrices,z_scale,component, interactive=True,clim=None):
 
  if component not in ("approximations", "details"):
    raise ValueError("Component can only be 'approximations' or 'details'")
  
  if component == "details":
    cmap="coolwarm"
    if clim is None:
      clim=detail_color_limit(matrices)
  else:
    cmap="viridis"
    if clim is None :
      clim = (surface.data.min(), surface.data.max())
  min_level=min(matrices)
  for level in sorted(matrices, reverse=True):

    
    print(f"Level {level} General Info:")
    
    M = matrices[level]
    
    print("Minimum height:",np.min(M))
    
    print("Maximum height:",np.max(M))
    
    print("Standard deviation:", np.std(M))
   
    plot_x3p(
    surface,
    height_matrix=M,
    title=f"Level {level} {component}",
    cmap=cmap,
    clim=clim,
    z_scale=z_scale
    )

    
   #interactive feature
    if level != min_level and interactive:
      while True:
        response = input("Press Enter to continue or Q to terminate the loop: ")
        clean_response=response.strip().lower()#cleans up input 
        
        if clean_response == "q":
          remaining_levels=level - min_level
          print("Remaining levels unchecked:",remaining_levels)
          print("Quitting Program")
          return
       
        elif clean_response == "":
          break #break while loop not plot for loop
  
        else: 
          print("Invalid key")
  print(f'All {component} levels have been displayed')
 
        
visualize_levels(surface,approximations,5,"approximations")
visualize_levels(surface,details,5,"details")
     
   
   
  
  




#Visualize detail surfaces


    
    
    
    
    
    
  
  

  
  

    
  
    
  
  
  
  
     
    
    
  


  

  
