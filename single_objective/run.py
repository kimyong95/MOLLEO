from __future__ import print_function
import os

import argparse
import yaml
import os
import sys
sys.path.append(os.path.realpath(__file__))
from tdc import Oracle
from time import time 


class VinaDockingOracle:
    def __init__(self, oracle_name, cpu=4, exhaustiveness=8, n_poses=10, seed=1):
        import math
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        from rdkit import Chem
        from rdkit.Chem import AllChem
        import tdc.metadata
        import tdc.utils
        from vina import Vina

        self.name = oracle_name
        self.exhaustiveness = exhaustiveness
        self.n_poses = n_poses
        self.seed = seed
        self._math = math
        self._Chem = Chem
        self._AllChem = AllChem
        self._MoleculePreparation = MoleculePreparation
        self._PDBQTWriterLegacy = PDBQTWriterLegacy

        pdb_id = oracle_name.split("_")[0]
        box = tdc.metadata.docking_target_info[pdb_id]
        tdc.utils.receptor_load(pdb_id, path="./oracle")
        receptor_pdbqt = os.path.join("./oracle", f"{pdb_id}.pdbqt")
        self.vina = Vina(sf_name="vina", cpu=cpu, seed=seed, verbosity=0)
        self.vina.set_receptor(rigid_pdbqt_filename=receptor_pdbqt)
        self.vina.compute_vina_maps(center=list(box["center"]), box_size=list(box["size"]))

    def __call__(self, smiles):
        try:
            mol = self._Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0 or len(self._Chem.GetMolFrags(mol)) != 1:
                return self._math.nan
            conformer = self._Chem.AddHs(mol)
            if self._AllChem.EmbedMolecule(conformer, randomSeed=self.seed) != 0:
                return self._math.nan
            if self._AllChem.MMFFOptimizeMolecule(conformer, maxIters=1000) != 0:
                return self._math.nan
            pdbqt, success, _ = self._PDBQTWriterLegacy.write_string(
                self._MoleculePreparation().prepare(conformer)[0]
            )
            if not success:
                return self._math.nan
        except ValueError:
            return self._math.nan
        try:
            self.vina.set_ligand_from_string(pdbqt)
        except TypeError as error:
            if "PDBQT parsing error" not in str(error):
                raise
            return self._math.nan
        self.vina.dock(exhaustiveness=self.exhaustiveness, n_poses=self.n_poses)
        energies = self.vina.energies(n_poses=1)
        if len(energies) == 0:
            return self._math.nan
        energy = float(energies[0][0])
        return energy if self._math.isfinite(energy) else self._math.nan

def main():
    start_time = time() 
    parser = argparse.ArgumentParser()
    parser.add_argument('method', default='molleo')
    parser.add_argument('--smi_file', default=None)
    parser.add_argument('--config_default', default='hparams_default.yaml')
    parser.add_argument('--config_tune', default='hparams_tune.yaml')
    parser.add_argument('--pickle_directory', help='Directory containing pickle files with the distribution statistics', default=None)
    parser.add_argument('--n_jobs', type=int, default=-1)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--mol_lm', type=str, default=None, choices=[None, "BioT5", "MoleculeSTM", "GPT-4"])
    parser.add_argument('--model', type=str, default=os.environ.get("OPENAI_MODEL", "qwen4-35b-a3b"))
    parser.add_argument('--base_url', type=str, default=None, help="OpenAI-compatible API base URL (or set OPENAI_BASE_URL)")
    parser.add_argument('--api_key', type=str, default=None, help="API key (defaults to OPENAI_API_KEY or EMPTY)")
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--max_tokens', type=int, default=8192)
    parser.add_argument('--enable_thinking', action='store_true', default=False)
    parser.add_argument('--bin_size', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--max_oracle_calls', type=int, default=10000)
    parser.add_argument('--freq_log', type=int, default=100)
    parser.add_argument('--seed', type=int, nargs="+", default=[0])
    parser.add_argument('--oracles', nargs="+", default=["qed"]) ###
    parser.add_argument('--log_results', action='store_true')
    parser.add_argument('--log_dir', default="./results")
    args = parser.parse_args()


    args.method = args.method.lower() 

    path_main = os.path.dirname(os.path.realpath(__file__))
    path_main = os.path.join(path_main, "main", args.method)

    sys.path.append(path_main)
    
    print(args.method)
    # Add method name here when adding new ones

    from main.molleo.run import GB_GA_Optimizer as Optimizer



    if args.output_dir is None:
        args.output_dir = os.path.join(path_main, "results")
    
    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    if args.pickle_directory is None:
        args.pickle_directory = path_main
    
    for oracle_name in args.oracles:

        try:
            config_default = yaml.safe_load(open(args.config_default))
        except:
            config_default = yaml.safe_load(open(os.path.join(path_main, args.config_default)))
        if oracle_name.endswith("_docking"):
            oracle = VinaDockingOracle(oracle_name)
        else:
            oracle = Oracle(name = oracle_name)
        optimizer = Optimizer(args=args)
        if optimizer.mol_lm is not None:
            optimizer.mol_lm.task = [oracle_name]
        print(config_default)



        for seed in args.seed:
            print('seed', seed)
            optimizer.optimize(oracle=oracle, config=config_default, seed=seed)



    end_time = time()
    hours = (end_time - start_time) / 3600.0
    print('---- The whole process takes %.2f hours ----' % (hours))


if __name__ == "__main__":
    main()

