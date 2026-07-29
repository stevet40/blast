# Utils and wrappers for the pop-cosmos SED fitting code
import numpy as np
import os
import time
import pickle
import torch
import extinction
from astropy.cosmology import Planck18
from affine import sample
from speculator import PhotulatorModelStack
from pop_cosmos.emlines import EmLineEmulator
from pop_cosmos.utils import compute_derived_quantities, compute_mass_remaining

from django.conf import settings
from django.db.models import Q
from django.db.utils import ProgrammingError

from .host_utils import get_dust_maps
from .models import AperturePhotometry
from .models import Filter
from .object_store import ObjectStore

from host.log import get_logger
logger = get_logger(__name__)


if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

pop_cosmos_params = {
    "prior_fname": f"{settings.POP_COSMOS_ROOT}/catalogueModelT25.pt",
    "massulator_fname": f"{settings.POP_COSMOS_ROOT}/stellar_mass_",
    "photulator_fname": f"{settings.POP_COSMOS_ROOT}/photulator_models/model_4x128_alsing20_",
    "emline_s_fname": f"{settings.POP_COSMOS_ROOT}/emline_speculator_models",
    "emline_b_fname": f"{settings.POP_COSMOS_ROOT}/emline_bandpass_models",
    "speculator_fname": f"{settings.POP_COSMOS_ROOT}/speculator_models/speculator_"
}

# mapping between Blast filter names (key) and pop-cosmos names (value)
pop_cosmos_filter_mapping = {
    "GALEX_FUV":   "galex_FUV", 
    "GALEX_NUV":   "galex_NUV", 
    "DES_u":       "decam_u",
    "DES_g":       "decam_g",
    "DES_r":       "decam_r",
    "DES_i":       "decam_i",
    "DES_z":       "decam_z",
    "DES_Y":       "decam_Y",
    "SDSS_u":      "sdss_u0", 
    "SDSS_g":      "sdss_g0",
    "SDSS_r":      "sdss_r0",
    "SDSS_i":      "sdss_i0",
    "SDSS_z":      "sdss_z0",
    "PanSTARRS_g": "panstarrs_g",
    "PanSTARRS_r": "panstarrs_r",
    "PanSTARRS_i": "panstarrs_i",
    "PanSTARRS_z": "panstarrs_z",
    "PanSTARRS_y": "panstarrs_y",
    "2MASS_J":     "twomass_J",
    "2MASS_H":     "twomass_H",
    "2MASS_K":     "twomass_Ks",
    "WISE_W1":     "wise_w1",
    "WISE_W2":     "wise_w2",
    "WISE_W3":     "wise_w3",
    "WISE_W4":     "wise_w4"
}

def init_obs(transient):
    # get the apperture photometry object
    photometry = (
        AperturePhotometry.objects.filter(
            transient=transient, aperture__type__exact="global"
        )
        .filter(Q(is_validated="true") | Q(is_validated="contamination warning"))
        .prefetch_related()
    )
    filter_names = photometry.values_list("filter__name", flat=True)

    if not photometry.exists():
        raise ValueError(f"No host photometry of type global")

    if transient.host is None:
        raise ValueError("No host galaxy match")

    if transient.best_redshift > 1.5:
        # emulators don't work here
        return "redshift too high"

    try:
        all_filters = [filt for filt in Filter.objects.all().select_related()]
        trans_curves = [f.transmission_curve() for f in all_filters]
    except (ProgrammingError, ValueError) as err:
        logger.error(err)
        all_filters, trans_curves = [], []
        pass

    filters, fluxes_nMgy, flux_errors_nMgy = [], [], []
    for filter, trans_curve in zip(all_filters, trans_curves):
        try:
            if filter.name in filter_names:
                datapoint = photometry.get(filter=filter)
            else:
                continue
        except AperturePhotometry.MultipleObjectsReturned:
            raise

        if datapoint.flux is None:
            continue

        # correct for MW reddening
        mwebv = transient.host.milkyway_dust_reddening
        if mwebv is None:
            # try once more
            mwebv = get_dust_maps(transient.host.sky_coord)

        wave_eff = trans_curve.wave_effective
        ext_corr = extinction.fitzpatrick99(np.array([wave_eff]), mwebv * 3.1, r_v=3.1)[0]
        flux_mwcorr = datapoint.flux * 10 ** (0.4 * ext_corr)
        fluxerr_mwcorr = datapoint.flux_error * 10 ** (0.4 * ext_corr)

        filters.append(filter.name)
        fluxes_nMgy.append(flux_mwcorr/3.631) # microJy to nMgy
        flux_errors_nMgy.append(fluxerr_mwcorr/3.631) # microJy to nMgy

    return filters, np.array(fluxes_nMgy), np.array(flux_errors_nMgy)

def init_pop_cosmos():
    """
    Load the pop-cosmos prior.
    """
    model = torch.load(pop_cosmos_params["prior_fname"], map_location=device, weights_only=False)
    model.population_model.score_model.hutchpp = False
    model.population_model.score_model.xtrace = False
    return model

def init_massulator():
    """
    Load the mass fraction emulator.
    """
    mass_remaining_emulator = torch.load(
        f"{pop_cosmos_params['massulator_fname']}emulator.pt", 
        map_location="cpu", weights_only=False
    )
    mass_theta_shift, mass_theta_scale = pickle.load(
        open(f"{pop_cosmos_params['massulator_fname']}parameter_shift-scale.pkl", "rb")
    )
    mass_theta_shift = torch.from_numpy(mass_theta_shift)
    mass_theta_scale = torch.from_numpy(mass_theta_scale)
    return mass_remaining_emulator, mass_theta_shift, mass_theta_scale

def init_photulator(filter_names):
    """
    Load the photometry emulators.
    """
    photulator_names = [f"{pop_cosmos_params['photulator_fname']}{pop_cosmos_filter_mapping[filt]}_{device}.pt" for filt in filter_names]
    flux_emulators = PhotulatorModelStack("", photulator_names)
    for e in flux_emulators.emulators:
        e.eval()
        e.to(device)
    return flux_emulators

def init_speculator():
    """
    Load the SED emulators.
    """
    model_UV = torch.load(pop_cosmos_params["speculator_fname"]+"1000_4000.pt", map_location=device, weights_only=False)
    model_UV.eval()
    model_optical = torch.load(pop_cosmos_params["speculator_fname"]+"4000_11000.pt", map_location=device, weights_only=False)
    model_optical.eval()
    model_NIR = torch.load(pop_cosmos_params["speculator_fname"]+"11000_30000.pt", map_location=device, weights_only=False)
    model_NIR.eval()
    model_FIR = torch.load(pop_cosmos_params["speculator_fname"]+"30000_300000.pt", map_location=device, weights_only=False)
    model_FIR.eval()
    models = [model_UV, model_optical, model_NIR, model_FIR]
    return models

def init_emlines(filter_names):
    """
    Load the emission line flux emulators.
    """
    emline_emulator = EmLineEmulator(
        pop_cosmos_params["emline_s_fname"] + "/",
        pop_cosmos_params["emline_b_fname"] + "/",
        device, 
        [f"{pop_cosmos_filter_mapping[filt]}" for filt in filter_names],
        n_parameters=16,
        n_hidden=[128, 128, 128]
    )
    return emline_emulator

def fit_pop_cosmos(
        model, # pop-cosmos catalog model 
        flux_emulators, # photometry emulators
        emline_emulator, # emission line emulators
        fluxes_nMgy, # observed fluxes in nMgy
        flux_errors_nMgy, # flux errors in nMgy
        z, # best redshift to use for initial guess
        MAP=True, # if True, run MAP estimation
        n_iter=200, # number of iterations to run MAP estimation
        MCMC=True, # if True, run MCMC
        n_walkers=256, # number of walkers per affine ensemble
        n_steps=1000 # number of steps to run MCMC for
    ):
    """
    Run MAP estimate and/or MCMC.
    """
    f_obs = torch.from_numpy(fluxes_nMgy).to(torch.float32).to(device)
    f_err = torch.from_numpy(flux_errors_nMgy).to(torch.float32).to(device)

    gamma_em = torch.exp(model.ln_emline_scatters)
    beta_em = model.emline_offsets

    # Gaussian log likelihod
    def log_like(f_model, f_obs, f_err):
        ll = -0.5*((f_model - f_obs)/f_err)**2.
        return torch.sum(ll, dim=-1)

    # log posterior
    def log_prob(phi, f_obs, f_err):
        # Convert to SPS parameter space
        theta = model.phi2theta(phi)
        # Compute model magnitudes
        m_model = flux_emulators.magnitudes(
            model.emulator_parameter_transform(theta)[:,1:], theta[:,0].unsqueeze(-1)
        )
        # Compute model fluxes
        f_model = 10**(0.4*(22.5 - m_model)) # in nMgy
        
        # Emission line corrections
        #f_em = emline_emulator(model.emulator_parameter_transform(theta))
        #sigma_em = torch.sum(gamma_em * (1 + beta_em) * f_em, dim=-1)
        
        # Compute the log likelihood and log prior
        ll = log_like(
            f_model, #+ torch.sum(beta_em * f_em, dim=-1), 
            f_obs, f_err#torch.sqrt(f_err**2. + sigma_em**2.)
        )
        lp = model.population_model.log_prob(phi).flatten()
        
        return ll + lp

    # Define a Parameter object to optimize
    # Initial guess
    theta_guess = torch.tensor([[
        Planck18.distmod(z).value - 25.0, # log10(M) = 10 at best redshift
        0.0, # solar metallicity
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0, # flat SFH
        1.0, # dust2
        0.0, # calzetti
        1.0, # dust1 = dust2
       -6.0, # ln(f_AGN)
        3.0, # ln(tau_AGN)
        0.0, # solar metallicity
       -2.0, # log10(Ugas)
        z # best redshift guess
    ]]).to(torch.float32).to(device)
    phi_guess = model.theta2phi(theta_guess)

    if MAP is True:
        start = time.time()
        logger.info(f"starting MAP estimate [{n_iter} steps]")
        phi_map = torch.nn.Parameter(phi_guess)

        # Define a lambda function to optimize
        loss_func = lambda phi: -log_prob(phi, f_obs, f_err) 

        optimizer = torch.optim.Adam([phi_map], lr=1e-3)

        for _ in range(n_iter):
            optimizer.zero_grad()
            loss = loss_func(torch.nan_to_num(phi_map, neginf=-5, posinf=5))
            loss.backward(retain_graph=True)
            optimizer.step()
            
        phi_map = phi_map[0].detach()
        theta_map = model.phi2theta(phi_map).detach().cpu()
        end = time.time()
        logger.info(f"finished MAP estimate in {end-start:.3f} s [{(end-start)/n_iter:.3f} s/step]")
    else:
        phi_map = phi_guess
        theta_map = None
        logger.info("skipped MAP estimate")

    if MCMC is True:
        start = time.time()
        logger.info(f"starting MCMC [{n_steps} steps; 2x{n_walkers} walkers]")
        # two ensembles of walkers
        walkers1 = phi_map + torch.randn(n_walkers, 16)
        walkers2 = phi_map + torch.randn(n_walkers, 16)

        log_prob_func = lambda phi: log_prob(phi, f_obs, f_err) 

        with torch.no_grad():
            phi_chain = sample(log_prob_func, 16, n_walkers, n_steps, walkers1, walkers2, progress=False, save_lp=False)
            theta_chain = model.phi2theta(phi_chain).detach().cpu()
        end = time.time()
        logger.info(f"finished MCMC in {end-start:.3f} s [{(end-start)/n_steps:.3f} s/step]")
    else:
        theta_chain = None
        logger.info("skipped MCMC")

    return theta_map.unsqueeze(0), theta_chain

def pop_cosmos_result_to_blast(
        transient,
        filter_names,
        model,
        theta_map, 
        theta_chain,
        sed_emulators,
        flux_emulators,
        emline_emulator,
        mass_remaining_emulator,
        mass_theta_shift,
        mass_theta_scale,
        n_burn=None,
        n_thin=None,
        predict_all_filters=True,
        predict_sed=True,
        sed_output_root="/tmp"
    ):
    """
    Convert outputs to Blast format.
    """
    # final write paths
    canonical_parent_dir = os.path.join(settings.SED_OUTPUT_ROOT, transient.name)
    canonical_base_file_path = os.path.join(canonical_parent_dir, f"{transient.name}_global")
    canonical_map_file_path = f"{canonical_base_file_path}_pop_cosmos_MAP.npz"
    canonical_mcmc_file_path = f"{canonical_base_file_path}_pop_cosmos_MCMC.npz"
    # temporary scratch paths
    temp_parent_dir = os.path.join(sed_output_root, transient.name)
    temp_base_file_path = os.path.join(temp_parent_dir, f"{transient.name}_global")
    temp_map_file_path = f"{temp_base_file_path}_MAP.npz"
    temp_mcmc_file_path = f"{temp_base_file_path}_MCMC.npz"
    if not os.path.isdir(temp_parent_dir):
        os.makedirs(temp_parent_dir)

    if predict_all_filters is True:
        filter_names = list(pop_cosmos_filter_mapping.keys())
        flux_emulators = init_photulator(filter_names)
        emline_emulator = init_emlines(filter_names)

    if theta_map is not None:
        (log10M_formed, mw_age, log10SFR, log10sSFR, 
            M_frac_bins, log10SFR_bins, t_edge_bins) = compute_derived_quantities(
                theta_map, return_bins=True
            ) # computes derived quantities from the base parameters

        (log10M, log10sSFR, M_frac_remain) = compute_mass_remaining(
            log10M_formed, 
            log10sSFR, 
            theta_map, 
            mass_theta_shift, 
            mass_theta_scale, 
            mass_remaining_emulator
        )

        log10M_formed = log10M_formed.item()

        pop_cosmos_map_results = {
            "transient": transient,
            "log_mass": log10M_formed,
            "log_mass_remaining": log10M.item(),
            "log_sfr": log10SFR.item(),
            "log_ssfr": log10sSFR.item(),
            "age": mw_age.item(),
            "logzsol": theta_map[...,1].item(),
            "dust2": theta_map[...,8].item(),
            "dust_index": theta_map[...,9].item(),
            "dust1_fraction": theta_map[...,10].item(),
            "log_fagn": theta_map[...,11].item(),
            "log_agn_tau": theta_map[...,12].item(),
            "gas_logz": theta_map[...,13].item(),
            "gas_logu": theta_map[...,14].item(),
            "redshift": theta_map[...,15].item(),
            "mass_surviving_ratio": M_frac_remain.item(),
        }

        pop_cosmos_map_sfh = [
            {
                "transient": transient, 
                "logsfr": log10SFR_bins[...,i].item(), 
                "logsfr_tmin": t_edge_bins[...,i].item(), 
                "logsfr_tmax": t_edge_bins[...,i+1].item()
            } for i in range(7)
        ]

        model_mag = flux_emulators.magnitudes(
            model.emulator_parameter_transform(theta_map)[...,1:], theta_map[...,0]
        ).detach().cpu().numpy()
        model_flux_muJy = 3.631*10**(0.4*(22.5 - model_mag))
        pop_cosmos_map_photometry = [
            {
                "transient": transient,
                "filter": filt,
                "flux": model_flux_muJy[...,i],
                "mag": model_mag[...,i],
                "magsys": "AB"
            } for i, filt in enumerate(filter_names)
        ]

        if predict_sed is True:
            lsun = 3.846e33 # erg/s [cgs units]
            pc = 3.085677581467192e18 # cm [cgs units]

            rest_wave_Angstroms = np.concatenate([e.wavelengths for e in sed_emulators])
            obs_wave_Angstroms = (1.0 + theta_map[...,-1])*rest_wave_Angstroms
            log_lum_Lsol_Hz = np.concatenate([
                e.log_spectrum(
                    model.emulator_parameter_transform(theta_map)[...,1:]
                ).detach().cpu().numpy().flatten() + log10M_formed
                for e in sed_emulators
            ])
            lum_cgs = 10**(log_lum_Lsol_Hz) * lsun # Lsol/Hz -> erg/s/Hz
            dist_cm = 1e6 * pc * Planck18.luminosity_distance(theta_map[...,-1].item()).value # Mpc -> cm
            flux_cgs = lum_cgs / (4.0 * np.pi * dist_cm**2) # erg/s/hz -> erg/s/cm^2/Hz
            flux_muJy = flux_cgs * 1e29 # erg/s/cm^2/Hz -> muJy

            pop_cosmos_map_sed = {
                "transient" : transient,
                "rest_wavelength": rest_wave_Angstroms,
                "obs_wavelength": obs_wave_Angstroms,
                "log_luminosity": log_lum_Lsol_Hz,
                "flux": flux_muJy
            }
        else:
            pop_cosmos_map_sed = None

        # write to temp npz file
        np.savez(temp_map_file_path,
            params=pop_cosmos_map_results,
            sfh=pop_cosmos_map_sfh,
            phot=pop_cosmos_map_photometry,
            spec=pop_cosmos_map_sed
        )
    else:
        pop_cosmos_map_results = None
        pop_cosmos_map_sfh = None
        pop_cosmos_map_photometry = None
        pop_cosmos_map_sed = None

    if theta_chain is not None:
        # discard burnin, thin, and reshape
        theta_chain = theta_chain[n_burn::n_thin,...].reshape(-1, 16)

        (log10M_formed, mw_age, log10SFR, log10sSFR, 
            M_frac_bins, log10SFR_bins, t_edge_bins) = compute_derived_quantities(
                theta_map, return_bins=True
            ) # computes derived quantities from the base parameters

        (log10M, log10sSFR, M_frac_remain) = compute_mass_remaining(
            log10M_formed, 
            log10sSFR, 
            theta_map, 
            mass_theta_shift, 
            mass_theta_scale, 
            mass_remaining_emulator
        )

        model_mag = flux_emulators.magnitudes(
            model.emulator_parameter_transform(theta_chain)[...,1:], theta_chain[...,0]
        ).detach().cpu().numpy()
        model_flux_muJy = 3.631*10**(0.4*(22.5 - model_mag))

        pop_cosmos_mcmc_photometry = []
        for i, filt in enumerate(filter_names):
            m = np.percentile(model_mag[:,i], [16, 50, 84])
            f = np.percentile(model_flux_muJy[:,i], [16, 50, 84])
            pop_cosmos_mcmc_photometry += [{
                "transient": transient,
                "filter": filt,
                "flux_16": f[0],
                "flux_50": f[1],
                "flux_84": f[2],
                "mag_16": m[0],
                "mag_50": m[1],
                "mag_84": m[2],
                "magsys": "AB"
            }]

        if predict_sed is True:
            lsun = 3.846e33 # erg/s [cgs units]
            pc = 3.085677581467192e18 # cm [cgs units]

            rest_wave_Angstroms = np.concatenate([e.wavelengths for e in sed_emulators])
            log_lum_Lsol_Hz = np.hstack([
                e.log_spectrum(
                    model.emulator_parameter_transform(theta_chain)[...,1:]
                ).detach().cpu().numpy()
                for e in sed_emulators
            ]) + log10M_formed.detach().cpu().numpy()
            lum_cgs = 10**(log_lum_Lsol_Hz) * lsun # Lsol/Hz -> erg/s/Hz
            dist_cm = 1e6 * pc * Planck18.luminosity_distance(
                theta_chain[...,-1].detach().cpu().numpy()
            ).value[:,None] # Mpc -> cm
            flux_cgs = lum_cgs / (4.0 * np.pi * dist_cm**2) # erg/s/hz -> erg/s/cm^2/Hz
            flux_muJy = flux_cgs * 1e29 # erg/s/cm^2/Hz -> muJy

            l = np.percentile(log_lum_Lsol_Hz, [16, 50, 84], axis=0)
            f = np.percentile(flux_muJy, [16, 50, 84], axis=0)

            pop_cosmos_mcmc_sed = {
                "transient" : transient,
                "rest_wavelength": rest_wave_Angstroms,
                "log_luminosity_16": l[0],
                "log_luminosity_50": l[1],
                "log_luminosity_84": l[2],
                "flux_16": f[0],
                "flux_50": f[1],
                "flux_84": f[2],
            }
        else:
            pop_cosmos_mcmc_sed = None

        theta_chain = theta_chain.detach().cpu().numpy()

        log10M_formed = log10M_formed.detach().cpu().numpy()
        log10M = log10M.detach().cpu().numpy()
        mw_age = mw_age.detach().cpu().numpy()
        log10SFR = log10SFR.detach().cpu().numpy()
        log10sSFR = log10sSFR.detach().cpu().numpy()
        log10SFR_bins = log10SFR_bins.detach().cpu().numpy()
        t_edge_bins = t_edge_bins.detach().cpu().numpy()

        logmass_16, logmass_50, logmass_84 = np.percentile(log10M_formed, [16, 50, 84])
        logmass_remaining_16, logmass_remaining_50, logmass_remaining_84 = np.percentile(log10M, [16, 50, 84])
        age_16, age_50, age_84 = np.percentile(mw_age, [16, 50, 84])
        logsfr_16, logsfr_50, logsfr_84 = np.percentile(log10SFR, [16, 50, 84])
        logssfr_16, logssfr_50, logssfr_84 = np.percentile(log10sSFR, [16, 50, 84])
        logzsol_16, logzsol_50, logzsol_84 = np.percentile(theta_chain[:,1], [16, 50, 84])
        dust2_16, dust2_50, dust2_84 = np.percentile(theta_chain[:,8], [16, 50, 84])
        dust_index_16, dust_index_50, dust_index_84 = np.percentile(theta_chain[:,9], [16, 50, 84])
        dust1_fraction_16, dust1_fraction_50, dust1_fraction_84 = np.percentile(theta_chain[:,10], [16, 50, 84])
        log_fagn_16, log_fagn_50, log_fagn_84 = np.percentile(theta_chain[:,11], [16, 50, 84])
        log_agn_tau_16, log_agn_tau_50, log_agn_tau_84 = np.percentile(theta_chain[:,12], [16, 50, 84])
        gas_logz_16, gas_logz_50, gas_logz_84 = np.percentile(theta_chain[:,13], [16, 50, 84])
        gas_logu_16, gas_logu_50, gas_logu_84 = np.percentile(theta_chain[:,14], [16, 50, 84])
        redshift_16, redshift_50, redshift_84 = np.percentile(theta_chain[:,15], [16, 50, 84])

        pop_cosmos_mcmc_results = {
            "transient": transient,
            "log_mass_16": logmass_16,
            "log_mass_50": logmass_50,
            "log_mass_84": logmass_84,
            "log_mass_remaining_16": logmass_remaining_16,
            "log_mass_remaining_50": logmass_remaining_50,
            "log_mass_remaining_84": logmass_remaining_84,
            "log_sfr_16": logsfr_16,
            "log_sfr_50": logsfr_50,
            "log_sfr_84": logsfr_84,
            "log_ssfr_16": logssfr_16,
            "log_ssfr_50": logssfr_50,
            "log_ssfr_84": logssfr_84,
            "age_16": age_16,
            "age_50": age_50,
            "age_84": age_84,
            "logzsol_16": logzsol_16,
            "logzsol_50": logzsol_50,
            "logzsol_84": logzsol_84,
            "dust2_16": dust2_16,
            "dust2_50": dust2_50,
            "dust2_84": dust2_84,
            "dust_index_16": dust_index_16,
            "dust_index_50": dust_index_50,
            "dust_index_84": dust_index_84,
            "dust1_fraction_16": dust1_fraction_16,
            "dust1_fraction_50": dust1_fraction_50,
            "dust1_fraction_84": dust1_fraction_84,
            "log_fagn_16": log_fagn_16,
            "log_fagn_50": log_fagn_50,
            "log_fagn_84": log_fagn_84,
            "log_agn_tau_16": log_agn_tau_16,
            "log_agn_tau_50": log_agn_tau_50,
            "log_agn_tau_84": log_agn_tau_84,
            "gas_logz_16": gas_logz_16,
            "gas_logz_50": gas_logz_50,
            "gas_logz_84": gas_logz_84,
            "gas_logu_16": gas_logu_16,
            "gas_logu_50": gas_logu_50,
            "gas_logu_84": gas_logu_84,
            "redshift_16": redshift_16,
            "redshift_50": redshift_50,
            "redshift_84": redshift_84
        }

        pop_cosmos_mcmc_sfh = []
        for i in range(7):
            s = np.percentile(log10SFR_bins[:,i], [16, 50, 84])
            pop_cosmos_mcmc_sfh += [{
                "transient": transient, 
                "logsfr_16": s[0],
                "logsfr_50": s[1],
                "logsfr_84": s[2], 
                "logsfr_tmin": np.median(t_edge_bins[:,i]), 
                "logsfr_tmax": np.median(t_edge_bins[:,i+1])
            }]

        # write to temp npz file
        np.savez(temp_mcmc_file_path,
            params=pop_cosmos_mcmc_results,
            sfh=pop_cosmos_mcmc_sfh,
            phot=pop_cosmos_mcmc_photometry,
            spec=pop_cosmos_mcmc_sed
        )
    else:
        pop_cosmos_mcmc_results = None
        pop_cosmos_mcmc_sfh = None
        pop_cosmos_mcmc_photometry = None
        pop_cosmos_mcmc_sed = None 

    # add files to S3 bucket
    s3 = ObjectStore()
    if theta_map is not None:
        object_key = os.path.join(
            settings.S3_BASE_PATH, canonical_map_file_path
        )
        s3.put_object(path=object_key, file_path=temp_map_file_path)
        assert s3.object_exists(object_key)
        os.remove(temp_map_file_path)
    if theta_chain is not None:
        object_key = os.path.join(
            settings.S3_BASE_PATH, canonical_mcmc_file_path
        )
        s3.put_object(path=object_key, file_path=temp_mcmc_file_path)
        assert s3.object_exists(object_key)
        os.remove(temp_mcmc_file_path)

    return (pop_cosmos_map_results, pop_cosmos_map_sfh, pop_cosmos_map_photometry, pop_cosmos_map_sed,
        pop_cosmos_mcmc_results, pop_cosmos_mcmc_sfh, pop_cosmos_mcmc_photometry, pop_cosmos_mcmc_sed)

