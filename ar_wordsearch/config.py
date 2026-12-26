from dataclasses import dataclass

@dataclass(frozen=True)
class DetectionConfig:
    detect_width: int = 640     
    min_grid_area_ratio: float = 0.02  
    
    warp_cell_px: int = 40     
    min_rows: int = 8
    max_rows: int = 16


@dataclass(frozen=True)
class ReadingConfig:
    letter_size: int = 48      
    min_confidence: float = 0.55  
    tolerant_max_subs: int = 2   


@dataclass(frozen=True)
class TrackingConfig:         
    blur_var_threshold: float = 8.0 
    blur_best_frac: float = 0.5    
    recheck_frames: int = 15        
    remove_light: bool = True    
    max_drift_cells: float = 3.0   
    ema_jump_px: float = 7.0       

    lock_frames: int = 5
    lock_tol_frac: float = 0.01      

    vote_frames: int = 5
    read_timeout: int = 150
    reread_frames: int = 30         
    reread_max_frames: int = 240   
    read_max_occlusion: float = 0.10
    max_rotation_retries: int = 2

    max_features: int = 200
    min_tracked_points: int = 25
    min_inliers: int = 8
    ransac_thresh: float = 3.0
    fb_thresh: float = 1.5         
    max_reproj_error: float = 3.0
    max_fail_frames: int = 5
    ema_alpha: float = 0.4
    occ_diff_thresh: int = 45
    occ_cell_frac: float = 0.35
    replace_frac: float = 0.5
    replace_frames: int = 15

@dataclass(frozen=True)
class Config:
    detection: DetectionConfig = DetectionConfig()
    reading: ReadingConfig = ReadingConfig()
    tracking: TrackingConfig = TrackingConfig()
    mirror: bool = False
    debug: bool = False