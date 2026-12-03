{
  description = "Lean 4 (no Mathlib) for verify/lean";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
  outputs =
    { nixpkgs, ... }:
    {
      packages.aarch64-darwin.default = nixpkgs.legacyPackages.aarch64-darwin.lean4;
    };
}
