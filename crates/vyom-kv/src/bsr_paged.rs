//! FlashInfer Block-Sparse Row (BSR) Unified KV-Cache Manager, vLLM Paged Block
//! Allocator with Copy-on-Write Reference Counting, Radix-Tree Prefix Cache, and
//! Inspector-Executor (`plan` / `run`) Load-Balancing Scheduler.

use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet, VecDeque};
use thiserror::Error;

/// Default number of token positions stored per physical KV block.
pub const DEFAULT_KV_BLOCK_TOKENS: u32 = 16;

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum KvCacheError {
    #[error("Out of physical KV blocks on {device}: requested {requested}, available {available}")]
    OutOfBlocks {
        device: &'static str,
        requested: usize,
        available: usize,
    },
    #[error("Invalid sequence ID: {0}")]
    InvalidSequenceId(u64),
    #[error("Invalid physical block ID: {0}")]
    InvalidBlockId(u32),
    #[error("Invalid recurrent snapshot slot ID: {0}")]
    InvalidSnapshotSlot(u32),
}

/// Physical KV block metadata tracked by the block allocator.
#[derive(Debug, Clone)]
pub struct PhysicalKvBlock {
    pub block_id: u32,
    /// Reference count supporting prefix sharing, parallel sampling, and beam search.
    pub ref_count: u32,
    /// Number of valid token positions currently populated inside this block (0..=block_size).
    pub num_hashed_tokens: u32,
    /// Optional rolling hash of the prefix token sequence up to and including this block.
    pub prefix_hash: Option<u64>,
    /// Monotonic generation counter tracking block lifecycle to prevent Radix Cache Use-After-Free.
    pub generation: u64,
    /// Whether this physical block is currently indexed in `RadixPrefixCache`.
    pub pinned_in_radix: bool,
    /// Monotonic tick of last allocation, cache hit, or release into the evictable LRU pool.
    pub last_access_tick: u64,
}

/// vLLM-style Physical Block Allocator with Reference Counting and Copy-on-Write (CoW).
pub struct BlockAllocator {
    device_name: &'static str,
    block_size_tokens: u32,
    blocks: Vec<PhysicalKvBlock>,
    free_list: VecDeque<u32>,
    evictable_blocks: HashSet<u32>,
    current_tick: u64,
}

impl BlockAllocator {
    pub fn new(device_name: &'static str, num_blocks: u32, block_size_tokens: u32) -> Self {
        let blocks = (0..num_blocks)
            .map(|id| PhysicalKvBlock {
                block_id: id,
                ref_count: 0,
                num_hashed_tokens: 0,
                prefix_hash: None,
                generation: 0,
                pinned_in_radix: false,
                last_access_tick: 0,
            })
            .collect();
        let free_list = (0..num_blocks).collect();

        Self {
            device_name,
            block_size_tokens,
            blocks,
            free_list,
            evictable_blocks: HashSet::new(),
            current_tick: 0,
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.current_tick = self.current_tick.wrapping_add(1);
        self.current_tick
    }

    #[inline]
    pub fn num_free_blocks(&self) -> usize {
        self.free_list.len()
    }

    #[inline]
    pub fn num_evictable_blocks(&self) -> usize {
        self.evictable_blocks.len()
    }

    #[inline]
    pub fn num_available_blocks(&self) -> usize {
        self.free_list.len() + self.evictable_blocks.len()
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn block_size_tokens(&self) -> u32 {
        self.block_size_tokens
    }

    /// Allocates a single physical block from `free_list` and initializes its reference count to 1.
    pub fn allocate_block(&mut self) -> Result<u32, KvCacheError> {
        let block_id = self
            .free_list
            .pop_front()
            .ok_or(KvCacheError::OutOfBlocks {
                device: self.device_name,
                requested: 1,
                available: 0,
            })?;

        let tick = self.next_tick();
        let blk = &mut self.blocks[block_id as usize];
        blk.ref_count = 1;
        blk.generation += 1;
        blk.num_hashed_tokens = 0;
        blk.prefix_hash = None;
        blk.pinned_in_radix = false;
        blk.last_access_tick = tick;
        Ok(block_id)
    }

    /// Returns the lifecycle generation counter for a physical block.
    #[inline]
    pub fn get_generation(&self, block_id: u32) -> Result<u64, KvCacheError> {
        Ok(self
            .blocks
            .get(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?
            .generation)
    }

    /// Returns whether a physical block is currently pinned in the Radix prefix tree.
    #[inline]
    pub fn is_pinned(&self, block_id: u32) -> Result<bool, KvCacheError> {
        Ok(self
            .blocks
            .get(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?
            .pinned_in_radix)
    }

    /// Returns the monotonic last-access tick of a physical block.
    #[inline]
    pub fn last_access_tick(&self, block_id: u32) -> Result<u64, KvCacheError> {
        Ok(self
            .blocks
            .get(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?
            .last_access_tick)
    }

    /// True if `(block_id, expected_generation)` is either actively referenced (`ref_count > 0`)
    /// or resident in the Radix evictable LRU pool (`ref_count == 0 && pinned_in_radix`).
    #[inline]
    pub fn is_radix_reusable(&self, block_id: u32, expected_generation: u64) -> bool {
        self.blocks.get(block_id as usize).is_some_and(|blk| {
            blk.generation == expected_generation && (blk.ref_count > 0 || blk.pinned_in_radix)
        })
    }

    /// True if `(block_id, expected_generation)` is currently unreferenced and evictable from Radix.
    #[inline]
    pub fn is_evictable_with_gen(&self, block_id: u32, expected_generation: u64) -> bool {
        self.blocks.get(block_id as usize).is_some_and(|blk| {
            blk.generation == expected_generation && blk.ref_count == 0 && blk.pinned_in_radix
        })
    }

    /// Marks an actively referenced block as pinned in `RadixPrefixCache` and refreshes its LRU tick.
    pub fn pin_in_radix(&mut self, block_id: u32) -> Result<(), KvCacheError> {
        self.pin_in_radix_internal(block_id, None, 0)
    }

    /// Marks an actively referenced block as pinned in `RadixPrefixCache`, recording its rolling
    /// `prefix_hash` and `num_hashed_tokens`.
    pub fn pin_in_radix_with_hash(
        &mut self,
        block_id: u32,
        prefix_hash: u64,
        num_hashed_tokens: u32,
    ) -> Result<(), KvCacheError> {
        self.pin_in_radix_internal(block_id, Some(prefix_hash), num_hashed_tokens)
    }

    fn pin_in_radix_internal(
        &mut self,
        block_id: u32,
        prefix_hash: Option<u64>,
        num_hashed_tokens: u32,
    ) -> Result<(), KvCacheError> {
        let tick = self.next_tick();
        let blk = self
            .blocks
            .get_mut(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?;
        if blk.ref_count == 0 {
            return Err(KvCacheError::InvalidBlockId(block_id));
        }
        blk.pinned_in_radix = true;
        if let Some(h) = prefix_hash {
            blk.prefix_hash = Some(h);
            blk.num_hashed_tokens = num_hashed_tokens;
        }
        blk.last_access_tick = tick;
        Ok(())
    }

    /// Refreshes the monotonic access tick of a block already indexed in Radix.
    pub fn touch_block(&mut self, block_id: u32) -> Result<(), KvCacheError> {
        let tick = self.next_tick();
        let blk = self
            .blocks
            .get_mut(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?;
        blk.last_access_tick = tick;
        Ok(())
    }

    /// Evicts an unreferenced (`ref_count == 0`) Radix-pinned block, bumping its generation
    /// to prevent Use-After-Free aliasing and returning it to `free_list`.
    pub fn evict_pinned_block(&mut self, block_id: u32) -> Result<(), KvCacheError> {
        let blk = self
            .blocks
            .get_mut(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?;
        if blk.ref_count != 0 || !blk.pinned_in_radix {
            return Err(KvCacheError::InvalidBlockId(block_id));
        }
        self.evictable_blocks.remove(&block_id);
        blk.pinned_in_radix = false;
        blk.num_hashed_tokens = 0;
        blk.prefix_hash = None;
        blk.generation += 1;
        self.free_list.push_back(block_id);
        Ok(())
    }

    /// Increments reference count for an active or resident Radix physical block,
    /// removing it from `evictable_blocks` if it transitions from `0` to `1`.
    pub fn inc_ref(&mut self, block_id: u32) -> Result<(), KvCacheError> {
        let tick = self.next_tick();
        let blk = self
            .blocks
            .get_mut(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?;
        if blk.ref_count == 0 && !blk.pinned_in_radix {
            return Err(KvCacheError::InvalidBlockId(block_id));
        }
        if blk.ref_count == 0 {
            self.evictable_blocks.remove(&block_id);
        }
        blk.ref_count += 1;
        blk.last_access_tick = tick;
        Ok(())
    }

    /// Decrements reference count. When it hits `0`:
    /// - If `pinned_in_radix`, retains KV data intact on GPU and adds the block to `evictable_blocks` (returns `Ok(false)`).
    /// - Otherwise, clears metadata and pushes the block back to `free_list` (returns `Ok(true)`).
    pub fn free_block(&mut self, block_id: u32) -> Result<bool, KvCacheError> {
        let tick = self.next_tick();
        let blk = self
            .blocks
            .get_mut(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?;

        if blk.ref_count == 0 {
            return Err(KvCacheError::InvalidBlockId(block_id));
        }

        blk.ref_count -= 1;
        if blk.ref_count == 0 {
            if blk.pinned_in_radix {
                blk.last_access_tick = tick;
                self.evictable_blocks.insert(block_id);
                Ok(false)
            } else {
                blk.num_hashed_tokens = 0;
                blk.prefix_hash = None;
                self.free_list.push_back(block_id);
                Ok(true)
            }
        } else {
            Ok(false)
        }
    }

    #[inline]
    pub fn ref_count(&self, block_id: u32) -> Result<u32, KvCacheError> {
        Ok(self
            .blocks
            .get(block_id as usize)
            .ok_or(KvCacheError::InvalidBlockId(block_id))?
            .ref_count)
    }
}

/// Bounded free-list pool for INT8 Gated DeltaNet recurrent state snapshot slots.
/// When `num_slots == 0` (models without GDN layers), allocates 0 slots / 0 bytes.
#[derive(Debug, Clone, Default)]
pub struct RecurrentSnapshotAllocator {
    total_slots: u32,
    free_list: VecDeque<u32>,
    in_use: Vec<bool>,
}

impl RecurrentSnapshotAllocator {
    pub fn new(num_slots: u32) -> Self {
        if num_slots == 0 {
            return Self {
                total_slots: 0,
                free_list: VecDeque::new(),
                in_use: Vec::new(),
            };
        }
        Self {
            total_slots: num_slots,
            free_list: (0..num_slots).collect(),
            in_use: vec![false; num_slots as usize],
        }
    }

    #[inline]
    pub fn total_slots(&self) -> u32 {
        self.total_slots
    }

    #[inline]
    pub fn num_free_slots(&self) -> usize {
        self.free_list.len()
    }

    #[inline]
    pub fn is_slot_allocated(&self, slot: u32) -> bool {
        self.in_use.get(slot as usize).copied().unwrap_or(false)
    }

    /// Allocates one snapshot slot from `free_list`.
    pub fn allocate_slot(&mut self) -> Option<u32> {
        let slot = self.free_list.pop_front()?;
        if let Some(flag) = self.in_use.get_mut(slot as usize) {
            *flag = true;
        }
        Some(slot)
    }

    /// Returns an allocated snapshot slot back to `free_list`, ignoring invalid or already-free IDs.
    pub fn free_slot(&mut self, slot: u32) -> bool {
        let Some(flag) = self.in_use.get_mut(slot as usize) else {
            return false;
        };
        if !*flag {
            return false;
        }
        *flag = false;
        self.free_list.push_back(slot);
        true
    }
}

/// Radix-Tree node for automatic prefix KV block sharing across multi-turn prompts.
#[derive(Debug, Default)]
struct RadixNode {
    /// Mapped physical GPU block ID holding the KV states for the edge's token block.
    physical_block_id: Option<u32>,
    /// Monotonic generation counter of the allocated physical block.
    block_generation: u64,
    /// Optional INT8 Gated DeltaNet recurrent state snapshot slot at this block boundary.
    recurrent_snapshot_slot: Option<u32>,
    /// Child nodes keyed by the full block token sequence (`len == block_size_tokens`).
    children: HashMap<Vec<u32>, RadixNode>,
}

/// Radix-Tree Prefix Cache supporting multi-level shared prefix lookup and LRU leaf eviction.
#[derive(Debug, Default)]
pub struct RadixPrefixCache {
    root: RadixNode,
    block_size_tokens: u32,
}

impl RadixPrefixCache {
    pub fn new(block_size_tokens: u32) -> Self {
        Self {
            root: RadixNode::default(),
            block_size_tokens,
        }
    }

    #[inline]
    fn release_node_snapshot(
        node: &mut RadixNode,
        snapshot_allocator: Option<&mut RecurrentSnapshotAllocator>,
    ) {
        if let Some(slot) = node.recurrent_snapshot_slot.take()
            && let Some(alloc) = snapshot_allocator
        {
            let _ = alloc.free_slot(slot);
        }
    }

    fn release_subtree_snapshots(
        node: &mut RadixNode,
        snapshot_allocator: &mut Option<&mut RecurrentSnapshotAllocator>,
    ) {
        if let Some(slot) = node.recurrent_snapshot_slot.take()
            && let Some(alloc) = snapshot_allocator.as_deref_mut()
        {
            let _ = alloc.free_slot(slot);
        }
        for child in node.children.values_mut() {
            Self::release_subtree_snapshots(child, snapshot_allocator);
        }
    }

    /// Read-only traversal returning how many full blocks of `prompt_tokens`
    /// (`offset + blk_sz < prompt_tokens.len()`) are currently reusable in RAM Radix.
    pub fn matched_full_blocks(
        &self,
        prompt_tokens: &[u32],
        gpu_allocator: &BlockAllocator,
    ) -> usize {
        let blk_sz = self.block_size_tokens as usize;
        if blk_sz == 0 {
            return 0;
        }
        let mut matched_blocks = 0usize;
        let mut current = &self.root;
        let mut offset = 0usize;

        while offset + blk_sz < prompt_tokens.len() {
            let chunk = &prompt_tokens[offset..offset + blk_sz];
            if let Some(child) = current.children.get(chunk)
                && let Some(phys_id) = child.physical_block_id
                && gpu_allocator.is_radix_reusable(phys_id, child.block_generation)
            {
                matched_blocks += 1;
                current = child;
                offset += blk_sz;
                continue;
            }
            break;
        }
        matched_blocks
    }

    /// Traverses reusable prefix blocks strictly before the final token (`offset + blk_sz < prompt_tokens.len()`)
    /// and returns the deepest `(matched_tokens, snapshot_slot_id)` if a recurrent snapshot exists.
    pub fn lookup_prefix_recurrent_slot(
        &self,
        prompt_tokens: &[u32],
        gpu_allocator: &BlockAllocator,
        snapshot_allocator: &RecurrentSnapshotAllocator,
    ) -> Option<(usize, u32)> {
        let blk_sz = self.block_size_tokens as usize;
        if blk_sz == 0 || snapshot_allocator.total_slots() == 0 {
            return None;
        }
        let mut current = &self.root;
        let mut offset = 0usize;
        let mut best: Option<(usize, u32)> = None;

        while offset + blk_sz < prompt_tokens.len() {
            let chunk = &prompt_tokens[offset..offset + blk_sz];
            let Some(child) = current.children.get(chunk) else {
                break;
            };
            let Some(phys_id) = child.physical_block_id else {
                break;
            };
            if !gpu_allocator.is_radix_reusable(phys_id, child.block_generation) {
                break;
            }
            offset += blk_sz;
            if let Some(slot_id) = child.recurrent_snapshot_slot
                && snapshot_allocator.is_slot_allocated(slot_id)
            {
                best = Some((offset, slot_id));
            }
            current = child;
        }
        best
    }

    /// Attaches an allocated recurrent snapshot `slot_id` to the existing reusable Radix node
    /// at the exact end of `prefix_tokens`, automatically freeing any previously attached slot.
    pub fn attach_recurrent_snapshot_slot(
        &mut self,
        prefix_tokens: &[u32],
        slot_id: u32,
        gpu_allocator: &BlockAllocator,
        snapshot_allocator: &mut RecurrentSnapshotAllocator,
    ) -> Result<(), KvCacheError> {
        let blk_sz = self.block_size_tokens as usize;
        if blk_sz == 0 || prefix_tokens.is_empty() || prefix_tokens.len() % blk_sz != 0 {
            return Err(KvCacheError::InvalidSnapshotSlot(slot_id));
        }
        if !snapshot_allocator.is_slot_allocated(slot_id) {
            return Err(KvCacheError::InvalidSnapshotSlot(slot_id));
        }
        let num_blocks = prefix_tokens.len() / blk_sz;
        let mut current = &mut self.root;
        for blk_idx in 0..num_blocks {
            let chunk = &prefix_tokens[blk_idx * blk_sz..(blk_idx + 1) * blk_sz];
            let Some(child) = current.children.get_mut(chunk) else {
                return Err(KvCacheError::InvalidSnapshotSlot(slot_id));
            };
            let Some(phys_id) = child.physical_block_id else {
                return Err(KvCacheError::InvalidSnapshotSlot(slot_id));
            };
            if !gpu_allocator.is_radix_reusable(phys_id, child.block_generation) {
                return Err(KvCacheError::InvalidSnapshotSlot(slot_id));
            }
            current = child;
        }
        if let Some(old_slot) = current.recurrent_snapshot_slot.replace(slot_id)
            && old_slot != slot_id
        {
            let _ = snapshot_allocator.free_slot(old_slot);
        }
        Ok(())
    }

    /// Matches the longest sequence of full blocks strictly before the final token
    /// (`offset + blk_sz < prompt_tokens.len()`) and increments their ref counts.
    /// Returns `(matched_physical_blocks, matched_token_count)`.
    pub fn match_prefix(
        &self,
        prompt_tokens: &[u32],
        gpu_allocator: &mut BlockAllocator,
    ) -> Result<(Vec<u32>, usize), KvCacheError> {
        let blk_sz = self.block_size_tokens as usize;
        if blk_sz == 0 {
            return Ok((Vec::new(), 0));
        }
        let mut matched_blocks = Vec::new();
        let mut current = &self.root;
        let mut offset = 0;

        // Strictly `<` guarantees the final token is NEVER skipped, so exact block-aligned
        // replays still run at least one private tail block to compute fresh final logits.
        while offset + blk_sz < prompt_tokens.len() {
            let chunk = &prompt_tokens[offset..offset + blk_sz];

            if let Some(child) = current.children.get(chunk)
                && let Some(phys_id) = child.physical_block_id
                && gpu_allocator.is_radix_reusable(phys_id, child.block_generation)
            {
                gpu_allocator.inc_ref(phys_id)?;
                matched_blocks.push(phys_id);
                current = child;
                offset += blk_sz;
                continue;
            }
            break;
        }

        Ok((matched_blocks, offset))
    }

    /// Inserts GPU-computed full blocks from a sequence into the Radix Tree for future prefix reuse,
    /// returning `(prefix_hash, block_tokens, phys_blk)` for each newly indexed physical block.
    pub fn insert_prefix_returning_new(
        &mut self,
        tokens: &[u32],
        physical_blocks: &[u32],
        gpu_allocator: &mut BlockAllocator,
    ) -> Vec<(u64, Vec<u32>, u32)> {
        self.insert_prefix_returning_new_with_snapshots(
            tokens,
            physical_blocks,
            gpu_allocator,
            None,
        )
    }

    /// Inserts GPU-computed full blocks from a sequence into the Radix Tree, freeing any stale
    /// recurrent snapshot slots when un-reusable nodes are replaced.
    pub fn insert_prefix_returning_new_with_snapshots(
        &mut self,
        tokens: &[u32],
        physical_blocks: &[u32],
        gpu_allocator: &mut BlockAllocator,
        mut snapshot_allocator: Option<&mut RecurrentSnapshotAllocator>,
    ) -> Vec<(u64, Vec<u32>, u32)> {
        let blk_sz = self.block_size_tokens as usize;
        if blk_sz == 0 {
            return Vec::new();
        }
        let num_full_blocks = (tokens.len() / blk_sz).min(physical_blocks.len());
        if num_full_blocks == 0 {
            return Vec::new();
        }
        let hashes =
            crate::ssd_cache::compute_prefix_hashes(&tokens[..num_full_blocks * blk_sz], blk_sz);
        let mut newly_inserted = Vec::new();
        let mut current = &mut self.root;

        for (blk_idx, &phys_id) in physical_blocks.iter().enumerate().take(num_full_blocks) {
            let chunk = &tokens[blk_idx * blk_sz..(blk_idx + 1) * blk_sz];
            let prefix_hash = hashes[blk_idx];

            if current.children.contains_key(chunk) {
                let child = current
                    .children
                    .get_mut(chunk)
                    .expect("checked child presence");
                if let Some(existing_id) = child.physical_block_id
                    && gpu_allocator.is_radix_reusable(existing_id, child.block_generation)
                {
                    let _ = gpu_allocator.touch_block(existing_id);
                    current = child;
                    continue;
                }
                Self::release_node_snapshot(child, snapshot_allocator.as_deref_mut());
                if !gpu_allocator.is_pinned(phys_id).unwrap_or(true)
                    && gpu_allocator
                        .pin_in_radix_with_hash(phys_id, prefix_hash, blk_sz as u32)
                        .is_ok()
                {
                    child.physical_block_id = Some(phys_id);
                    child.block_generation = gpu_allocator.get_generation(phys_id).unwrap_or(0);
                    newly_inserted.push((prefix_hash, chunk.to_vec(), phys_id));
                    current = child;
                    continue;
                }
                break;
            }

            if gpu_allocator.is_pinned(phys_id).unwrap_or(true)
                || gpu_allocator
                    .pin_in_radix_with_hash(phys_id, prefix_hash, blk_sz as u32)
                    .is_err()
            {
                break;
            }
            let blk_gen = gpu_allocator.get_generation(phys_id).unwrap_or(0);
            current.children.insert(
                chunk.to_vec(),
                RadixNode {
                    physical_block_id: Some(phys_id),
                    block_generation: blk_gen,
                    recurrent_snapshot_slot: None,
                    children: HashMap::new(),
                },
            );
            newly_inserted.push((prefix_hash, chunk.to_vec(), phys_id));
            current = current.children.get_mut(chunk).expect("just inserted");
        }
        newly_inserted
    }

    /// Inserts GPU-computed full blocks from a sequence into the Radix Tree for future prefix reuse
    /// and marks newly indexed blocks as `pinned_in_radix`.
    pub fn insert_prefix(
        &mut self,
        tokens: &[u32],
        physical_blocks: &[u32],
        gpu_allocator: &mut BlockAllocator,
    ) {
        let _ = self.insert_prefix_returning_new(tokens, physical_blocks, gpu_allocator);
    }

    /// Registers a single SSD-restored physical block into `RadixPrefixCache` after verifying
    /// every ancestor block along `prefix_tokens` is currently reusable, pinning `phys_blk`
    /// (`pinned_in_radix = true`).
    pub fn insert_restored_prefix_block(
        &mut self,
        prefix_tokens: &[u32],
        phys_blk: u32,
        prefix_hash: u64,
        gpu_allocator: &mut BlockAllocator,
    ) -> Result<(), KvCacheError> {
        self.insert_restored_prefix_block_with_snapshots(
            prefix_tokens,
            phys_blk,
            prefix_hash,
            gpu_allocator,
            None,
        )
    }

    /// Registers a single SSD-restored physical block into `RadixPrefixCache`, freeing any stale
    /// recurrent snapshot slot if an un-reusable child node is replaced.
    pub fn insert_restored_prefix_block_with_snapshots(
        &mut self,
        prefix_tokens: &[u32],
        phys_blk: u32,
        prefix_hash: u64,
        gpu_allocator: &mut BlockAllocator,
        snapshot_allocator: Option<&mut RecurrentSnapshotAllocator>,
    ) -> Result<(), KvCacheError> {
        let blk_sz = self.block_size_tokens as usize;
        if blk_sz == 0 || prefix_tokens.is_empty() || prefix_tokens.len() % blk_sz != 0 {
            return Err(KvCacheError::InvalidBlockId(phys_blk));
        }
        let num_blocks = prefix_tokens.len() / blk_sz;
        let mut current = &mut self.root;

        for blk_idx in 0..(num_blocks - 1) {
            let chunk = &prefix_tokens[blk_idx * blk_sz..(blk_idx + 1) * blk_sz];
            let Some(child) = current.children.get_mut(chunk) else {
                return Err(KvCacheError::InvalidBlockId(phys_blk));
            };
            let Some(pid) = child.physical_block_id else {
                return Err(KvCacheError::InvalidBlockId(phys_blk));
            };
            if !gpu_allocator.is_radix_reusable(pid, child.block_generation) {
                return Err(KvCacheError::InvalidBlockId(phys_blk));
            }
            current = child;
        }

        let leaf_chunk = &prefix_tokens[(num_blocks - 1) * blk_sz..];
        if gpu_allocator.is_pinned(phys_blk)? {
            return Err(KvCacheError::InvalidBlockId(phys_blk));
        }

        if let Some(child) = current.children.get_mut(leaf_chunk) {
            if let Some(existing_id) = child.physical_block_id
                && gpu_allocator.is_radix_reusable(existing_id, child.block_generation)
            {
                return Err(KvCacheError::InvalidBlockId(phys_blk));
            }
            Self::release_node_snapshot(child, snapshot_allocator);
            gpu_allocator.pin_in_radix_with_hash(phys_blk, prefix_hash, blk_sz as u32)?;
            child.physical_block_id = Some(phys_blk);
            child.block_generation = gpu_allocator.get_generation(phys_blk)?;
            return Ok(());
        }

        gpu_allocator.pin_in_radix_with_hash(phys_blk, prefix_hash, blk_sz as u32)?;
        let blk_gen = gpu_allocator.get_generation(phys_blk)?;
        current.children.insert(
            leaf_chunk.to_vec(),
            RadixNode {
                physical_block_id: Some(phys_blk),
                block_generation: blk_gen,
                recurrent_snapshot_slot: None,
                children: HashMap::new(),
            },
        );
        Ok(())
    }

    fn prune_dead_subtrees(
        node: &mut RadixNode,
        gpu_allocator: &BlockAllocator,
        mut snapshot_allocator: Option<&mut RecurrentSnapshotAllocator>,
        is_root: bool,
    ) -> bool {
        node.children.retain(|_, child| {
            let dead = Self::prune_dead_subtrees(
                child,
                gpu_allocator,
                snapshot_allocator.as_deref_mut(),
                false,
            );
            if dead {
                Self::release_subtree_snapshots(child, &mut snapshot_allocator);
            }
            !dead
        });
        if is_root {
            return false;
        }
        let phys_reusable = node
            .physical_block_id
            .is_some_and(|pid| gpu_allocator.is_radix_reusable(pid, node.block_generation));
        if !phys_reusable {
            Self::release_node_snapshot(node, snapshot_allocator);
        }
        node.children.is_empty() && !phys_reusable
    }

    fn find_lru_leaf_target(
        node: &RadixNode,
        gpu_allocator: &BlockAllocator,
        best: &mut Option<(u64, u32)>,
    ) {
        if node.children.is_empty() {
            if let Some(pid) = node.physical_block_id
                && gpu_allocator.is_evictable_with_gen(pid, node.block_generation)
            {
                let tick = gpu_allocator.last_access_tick(pid).unwrap_or(u64::MAX);
                let cand = (tick, pid);
                if best.is_none_or(|cur| cand < cur) {
                    *best = Some(cand);
                }
            }
            return;
        }
        for child in node.children.values() {
            Self::find_lru_leaf_target(child, gpu_allocator, best);
        }
    }

    fn remove_leaf_by_phys_id(
        node: &mut RadixNode,
        target_phys_id: u32,
        gpu_allocator: &BlockAllocator,
        mut snapshot_allocator: Option<&mut RecurrentSnapshotAllocator>,
        is_root: bool,
    ) -> (bool, bool) {
        let mut removed_target = false;
        let mut empty_keys = Vec::new();
        for (key, child) in &mut node.children {
            if child.children.is_empty() && child.physical_block_id == Some(target_phys_id) {
                empty_keys.push(key.clone());
                removed_target = true;
                break;
            }
            let (found, child_now_dead) = Self::remove_leaf_by_phys_id(
                child,
                target_phys_id,
                gpu_allocator,
                snapshot_allocator.as_deref_mut(),
                false,
            );
            if found {
                if child_now_dead {
                    empty_keys.push(key.clone());
                }
                removed_target = true;
                break;
            }
        }
        for k in empty_keys {
            if let Some(mut removed_child) = node.children.remove(&k) {
                Self::release_subtree_snapshots(&mut removed_child, &mut snapshot_allocator);
            }
        }
        let phys_reusable = node
            .physical_block_id
            .is_some_and(|pid| gpu_allocator.is_radix_reusable(pid, node.block_generation));
        if !is_root && !phys_reusable {
            Self::release_node_snapshot(node, snapshot_allocator);
        }
        let self_dead = !is_root && node.children.is_empty() && !phys_reusable;
        (removed_target, self_dead)
    }

    /// Evicts the least-recently-used leaf block (`ref_count == 0` and no active/resident children),
    /// prunes any empty parent chain cleanly, increments its generation, and returns it to `free_list`.
    pub fn evict_lru_leaf(
        &mut self,
        gpu_allocator: &mut BlockAllocator,
    ) -> Result<u32, KvCacheError> {
        self.evict_lru_leaf_with_snapshots(gpu_allocator, None)
    }

    /// Evicts the least-recently-used leaf block and automatically frees any recurrent snapshot
    /// slots attached to evicted or pruned Radix nodes back into `snapshot_allocator`.
    pub fn evict_lru_leaf_with_snapshots(
        &mut self,
        gpu_allocator: &mut BlockAllocator,
        mut snapshot_allocator: Option<&mut RecurrentSnapshotAllocator>,
    ) -> Result<u32, KvCacheError> {
        Self::prune_dead_subtrees(
            &mut self.root,
            gpu_allocator,
            snapshot_allocator.as_deref_mut(),
            true,
        );
        let mut best: Option<(u64, u32)> = None;
        Self::find_lru_leaf_target(&self.root, gpu_allocator, &mut best);
        let Some((_, target_phys_id)) = best else {
            return Err(KvCacheError::OutOfBlocks {
                device: "GPU",
                requested: 1,
                available: gpu_allocator.num_available_blocks(),
            });
        };
        let (removed, _) = Self::remove_leaf_by_phys_id(
            &mut self.root,
            target_phys_id,
            gpu_allocator,
            snapshot_allocator,
            true,
        );
        if !removed {
            return Err(KvCacheError::InvalidBlockId(target_phys_id));
        }
        gpu_allocator.evict_pinned_block(target_phys_id)?;
        Ok(target_phys_id)
    }
}

/// Logical-to-physical block table for a single active sequence.
#[derive(Debug, Clone)]
pub struct SequenceBlockTable {
    pub seq_id: u64,
    pub logical_blocks: Vec<u32>,
    pub total_tokens: u32,
}

impl SequenceBlockTable {
    /// Number of valid tokens stored in the final page (`1..=block_size_tokens`).
    #[inline]
    pub fn last_page_len(&self, block_size_tokens: u32) -> u32 {
        match self.total_tokens % block_size_tokens {
            0 if self.total_tokens > 0 => block_size_tokens,
            rem => rem,
        }
    }
}

/// FlashInfer Unified Block-Sparse Row (BSR) KV-Cache Descriptor passed to GPU kernels.
#[derive(Debug, Clone, Default)]
pub struct BsrKvLayout {
    /// Row pointer array of length `batch_size + 1` indexing into `indices`.
    pub page_indptr: Vec<i32>,
    /// Contiguous array of physical KV block IDs across all batched sequences.
    pub page_indices: Vec<i32>,
    /// Number of valid tokens in the final page of each sequence (`batch_size`).
    pub last_page_len: Vec<i32>,
}

/// Single CTA (Cooperative Thread Array / Threadgroup) work tile generated during `plan()`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct CtaWorkTile {
    /// Request index within the current batch (`0..batch_size`).
    pub request_idx: u32,
    /// Starting KV block offset inside the request's logical block table.
    pub kv_block_start: u32,
    /// Number of KV blocks assigned to this CTA tile for partial attention reduction.
    pub kv_block_count: u32,
    /// Flag (1 or 0) indicating whether this request is split across multiple CTAs.
    pub is_split_k: u32,
}

/// Cached Inspector-Executor Scheduling Plan produced once per generation step on CPU
/// and reused across all attention layers on the GPU.
#[derive(Debug, Clone, Default)]
pub struct FlashInferSchedulePlan {
    pub bsr_layout: BsrKvLayout,
    pub cta_work_tiles: Vec<CtaWorkTile>,
    pub max_blocks_per_cta: u32,
    /// `true` when `bsr_layout` uses the deduplicated single-sequence prefill layout
    /// (`page_indptr[i + 1]` = total visible blocks from index 0 in `page_indices`).
    pub layout_dedup: bool,
}

impl FlashInferSchedulePlan {
    /// Constructs an empty schedule plan without allocating heap vectors.
    pub fn empty() -> Self {
        Self {
            bsr_layout: BsrKvLayout {
                page_indptr: Vec::new(),
                page_indices: Vec::new(),
                last_page_len: Vec::new(),
            },
            cta_work_tiles: Vec::new(),
            max_blocks_per_cta: 1,
            layout_dedup: false,
        }
    }
}

/// Unified KV-Cache Manager combining vLLM Paged Allocation, Radix Prefix Sharing,
/// and FlashInfer BSR Inspector-Executor Scheduling.
pub struct PagedKvCacheManager {
    pub gpu_allocator: BlockAllocator,
    pub radix_cache: RadixPrefixCache,
    pub recurrent_allocator: RecurrentSnapshotAllocator,
    sequences: HashMap<u64, SequenceBlockTable>,
}

impl PagedKvCacheManager {
    pub fn new(num_gpu_blocks: u32, num_cpu_swap_blocks: u32, block_size_tokens: u32) -> Self {
        Self::new_with_recurrent_slots(num_gpu_blocks, num_cpu_swap_blocks, block_size_tokens, 0)
    }

    /// Creates a `PagedKvCacheManager` with a bounded pool of INT8 Gated DeltaNet snapshot slots
    /// (`0` slots / `0` bytes for pure-GQA models).
    pub fn new_with_recurrent_slots(
        num_gpu_blocks: u32,
        _num_cpu_swap_blocks: u32,
        block_size_tokens: u32,
        num_snapshot_slots: u32,
    ) -> Self {
        Self {
            gpu_allocator: BlockAllocator::new("GPU", num_gpu_blocks, block_size_tokens),
            radix_cache: RadixPrefixCache::new(block_size_tokens),
            recurrent_allocator: RecurrentSnapshotAllocator::new(num_snapshot_slots),
            sequences: HashMap::new(),
        }
    }

    /// Allocates one physical block from `free_list`, or evicts the oldest LRU leaf
    /// from `RadixPrefixCache` if `free_list` is empty.
    pub fn allocate_block_or_evict(&mut self) -> Result<u32, KvCacheError> {
        if self.gpu_allocator.num_free_blocks() == 0
            && self.gpu_allocator.num_evictable_blocks() > 0
        {
            self.radix_cache.evict_lru_leaf_with_snapshots(
                &mut self.gpu_allocator,
                Some(&mut self.recurrent_allocator),
            )?;
        }
        self.gpu_allocator.allocate_block()
    }

    /// Read-only count of full blocks in `prompt_tokens` currently reusable in RAM Radix.
    pub fn ram_matched_full_blocks(&self, prompt_tokens: &[u32]) -> usize {
        self.radix_cache
            .matched_full_blocks(prompt_tokens, &self.gpu_allocator)
    }

    /// Attaches a slot previously allocated from `self.recurrent_allocator` to the Radix node
    /// at the exact end of `prefix_tokens`, automatically freeing any replaced snapshot slot.
    pub fn attach_recurrent_snapshot_slot(
        &mut self,
        prefix_tokens: &[u32],
        slot_id: u32,
    ) -> Result<(), KvCacheError> {
        self.radix_cache.attach_recurrent_snapshot_slot(
            prefix_tokens,
            slot_id,
            &self.gpu_allocator,
            &mut self.recurrent_allocator,
        )
    }

    /// Looks up the deepest reusable Radix prefix strictly before the final token that carries
    /// an allocated INT8 GDN snapshot slot, returning `(matched_tokens, slot_id)`.
    pub fn lookup_prefix_recurrent_slot(&self, prompt_tokens: &[u32]) -> Option<(usize, u32)> {
        self.radix_cache.lookup_prefix_recurrent_slot(
            prompt_tokens,
            &self.gpu_allocator,
            &self.recurrent_allocator,
        )
    }

    /// Registers a newly restored SSD prefix block into `RadixPrefixCache` (`pinned_in_radix = true`).
    pub fn insert_restored_prefix_block(
        &mut self,
        prefix_tokens: &[u32],
        phys_blk: u32,
        prefix_hash: u64,
    ) -> Result<(), KvCacheError> {
        self.radix_cache
            .insert_restored_prefix_block_with_snapshots(
                prefix_tokens,
                phys_blk,
                prefix_hash,
                &mut self.gpu_allocator,
                Some(&mut self.recurrent_allocator),
            )
    }

    /// Registers a new request prompt, reusing cached prefix blocks from the Radix Tree
    /// and allocating fresh (or LRU-evicted) physical blocks only for the uncached suffix.
    ///
    /// Note: Uncomputed suffix blocks are NOT inserted into the Radix Tree here; callers must
    /// invoke `commit_computed_prefix` once GPU prefill populates their KV states.
    pub fn allocate_sequence(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[u32],
    ) -> Result<usize, KvCacheError> {
        let blk_sz = self.gpu_allocator.block_size_tokens() as usize;
        let (mut logical_blocks, matched_tokens) = self
            .radix_cache
            .match_prefix(prompt_tokens, &mut self.gpu_allocator)?;

        let total_needed_blocks = prompt_tokens.len().div_ceil(blk_sz);
        let additional_blocks = total_needed_blocks.saturating_sub(logical_blocks.len());

        let available = self.gpu_allocator.num_available_blocks();
        if available < additional_blocks {
            // Roll back incremented prefix ref counts on OOM
            for &blk_id in &logical_blocks {
                let _ = self.gpu_allocator.free_block(blk_id);
            }
            return Err(KvCacheError::OutOfBlocks {
                device: "GPU",
                requested: additional_blocks,
                available,
            });
        }

        for _ in 0..additional_blocks {
            match self.allocate_block_or_evict() {
                Ok(blk_id) => logical_blocks.push(blk_id),
                Err(err) => {
                    for &blk_id in &logical_blocks {
                        let _ = self.gpu_allocator.free_block(blk_id);
                    }
                    return Err(err);
                }
            }
        }

        self.sequences.insert(
            seq_id,
            SequenceBlockTable {
                seq_id,
                logical_blocks,
                total_tokens: prompt_tokens.len() as u32,
            },
        );

        Ok(matched_tokens)
    }

    /// Commits GPU-computed full blocks of `seq_id` into `RadixPrefixCache`, marks them
    /// `pinned_in_radix = true`, and returns `(prefix_hash, block_tokens, phys_blk)` for
    /// each newly indexed block (skipping blocks already present in RAM Radix).
    pub fn commit_computed_prefix_returning_new(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        computed_tokens: usize,
    ) -> Result<Vec<(u64, Vec<u32>, u32)>, KvCacheError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
        let blk_sz = self.gpu_allocator.block_size_tokens() as usize;
        if blk_sz == 0 {
            return Ok(Vec::new());
        }
        let valid_tokens = computed_tokens
            .min(tokens.len())
            .min(seq.total_tokens as usize);
        let num_full_blocks = (valid_tokens / blk_sz).min(seq.logical_blocks.len());
        if num_full_blocks == 0 {
            return Ok(Vec::new());
        }
        Ok(self.radix_cache.insert_prefix_returning_new_with_snapshots(
            &tokens[..num_full_blocks * blk_sz],
            &seq.logical_blocks[..num_full_blocks],
            &mut self.gpu_allocator,
            Some(&mut self.recurrent_allocator),
        ))
    }

    /// Commits GPU-computed full blocks of `seq_id` into `RadixPrefixCache` and marks them
    /// `pinned_in_radix = true`. Never commits partial tail blocks.
    pub fn commit_computed_prefix(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        computed_tokens: usize,
    ) -> Result<(), KvCacheError> {
        let _ = self.commit_computed_prefix_returning_new(seq_id, tokens, computed_tokens)?;
        Ok(())
    }

    /// Appends one new token slot during autoregressive decoding, performing Copy-on-Write (CoW)
    /// if the tail physical block is shared (`ref_count > 1`) or Radix-pinned (`pinned_in_radix`).
    pub fn append_token_slot(
        &mut self,
        seq_id: u64,
    ) -> Result<(u32, Option<(u32, u32)>), KvCacheError> {
        let blk_sz = self.gpu_allocator.block_size_tokens();
        let (needs_new_block, tail_phys_id) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
            if seq.total_tokens % blk_sz == 0 {
                (true, 0)
            } else {
                let tail = *seq
                    .logical_blocks
                    .last()
                    .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
                (false, tail)
            }
        };

        if needs_new_block {
            // Current tail block is completely full; allocate a fresh (or LRU-evicted) physical block
            let new_blk = self.allocate_block_or_evict()?;
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
            seq.logical_blocks.push(new_blk);
            seq.total_tokens += 1;
            Ok((new_blk, None))
        } else {
            // Tail block has free slots; perform CoW if shared or pinned in Radix
            let need_cow = self.gpu_allocator.ref_count(tail_phys_id)? > 1
                || self.gpu_allocator.is_pinned(tail_phys_id)?;
            if need_cow {
                let fresh_phys_id = self.allocate_block_or_evict()?;
                self.gpu_allocator.free_block(tail_phys_id)?;
                let seq = self
                    .sequences
                    .get_mut(&seq_id)
                    .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
                if let Some(last_slot) = seq.logical_blocks.last_mut() {
                    *last_slot = fresh_phys_id;
                }
                seq.total_tokens += 1;
                Ok((fresh_phys_id, Some((tail_phys_id, fresh_phys_id))))
            } else {
                let seq = self
                    .sequences
                    .get_mut(&seq_id)
                    .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
                seq.total_tokens += 1;
                Ok((tail_phys_id, None))
            }
        }
    }

    /// Forks an existing sequence (for beam search or parallel candidate sampling)
    /// by sharing all physical blocks via reference count increments.
    pub fn fork_sequence(
        &mut self,
        parent_seq_id: u64,
        child_seq_id: u64,
    ) -> Result<(), KvCacheError> {
        let parent = self
            .sequences
            .get(&parent_seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(parent_seq_id))?
            .clone();

        for &blk_id in &parent.logical_blocks {
            self.gpu_allocator.inc_ref(blk_id)?;
        }

        self.sequences.insert(
            child_seq_id,
            SequenceBlockTable {
                seq_id: child_seq_id,
                logical_blocks: parent.logical_blocks,
                total_tokens: parent.total_tokens,
            },
        );
        Ok(())
    }

    /// Frees a completed sequence and decrements reference counts on its physical blocks.
    pub fn free_sequence(&mut self, seq_id: u64) -> Result<(), KvCacheError> {
        let seq = self
            .sequences
            .remove(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;

        for blk_id in seq.logical_blocks {
            self.gpu_allocator.free_block(blk_id)?;
        }
        Ok(())
    }

    /// Returns the number of tokens currently tracked for `seq_id`.
    pub fn sequence_len(&self, seq_id: u64) -> Option<u32> {
        self.sequences.get(&seq_id).map(|s| s.total_tokens)
    }

    /// Rolls back a sequence's tracked length to `target_len`, freeing trailing physical blocks
    /// beyond `target_len` (used to discard rejected speculative draft tokens).
    pub fn rollback_sequence(&mut self, seq_id: u64, target_len: u32) -> Result<(), KvCacheError> {
        let blk_sz = self.gpu_allocator.block_size_tokens();
        let seq = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
        if target_len >= seq.total_tokens {
            return Ok(());
        }
        let keep_blocks = target_len.div_ceil(blk_sz) as usize;
        while seq.logical_blocks.len() > keep_blocks {
            if let Some(blk_id) = seq.logical_blocks.pop() {
                self.gpu_allocator.free_block(blk_id)?;
            }
        }
        seq.total_tokens = target_len;
        Ok(())
    }

    /// Whether this manager currently owns a page table for the sequence.
    #[inline]
    pub fn contains_sequence(&self, seq_id: u64) -> bool {
        self.sequences.contains_key(&seq_id)
    }

    /// Returns the (physical_block_id, slot_in_block) for a given sequence position.
    /// Used by speculative decoding to commit accepted bonus tokens' K/V to the cache.
    pub fn block_for_position(
        &self,
        seq_id: u64,
        position: u32,
    ) -> Result<(u32, u32), KvCacheError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
        let blk_sz = self.gpu_allocator.block_size_tokens() as usize;
        let blk_idx = position as usize / blk_sz;
        let slot_in_blk = position as usize % blk_sz;
        if blk_idx >= seq.logical_blocks.len() {
            return Err(KvCacheError::InvalidSequenceId(seq_id));
        }
        Ok((seq.logical_blocks[blk_idx], slot_in_blk as u32))
    }

    /// Reuses an existing `FlashInferSchedulePlan`'s heap buffers to avoid per-step allocations.
    pub fn build_schedule_plan_into(
        &self,
        active_seq_ids: &[u64],
        max_blocks_per_cta: u32,
        plan: &mut FlashInferSchedulePlan,
    ) -> Result<(), KvCacheError> {
        let blk_sz = self.gpu_allocator.block_size_tokens();
        let max_blk_cta = max_blocks_per_cta.max(1);

        plan.bsr_layout.page_indptr.clear();
        plan.bsr_layout.page_indices.clear();
        plan.bsr_layout.last_page_len.clear();
        plan.cta_work_tiles.clear();
        plan.max_blocks_per_cta = max_blk_cta;
        plan.layout_dedup = false;
        plan.bsr_layout.page_indptr.push(0);

        for (req_idx, &seq_id) in active_seq_ids.iter().enumerate() {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;

            plan.bsr_layout
                .page_indices
                .extend(seq.logical_blocks.iter().map(|&id| id as i32));
            plan.bsr_layout
                .page_indptr
                .push(plan.bsr_layout.page_indices.len() as i32);
            plan.bsr_layout
                .last_page_len
                .push(seq.last_page_len(blk_sz) as i32);

            let num_blocks = seq.logical_blocks.len() as u32;
            let eff_blk_cta = max_blk_cta.max(num_blocks.div_ceil(16));
            let is_split_k = u32::from(num_blocks > eff_blk_cta);
            for start_blk in (0..num_blocks).step_by(eff_blk_cta as usize) {
                let count = (num_blocks - start_blk).min(eff_blk_cta);
                plan.cta_work_tiles.push(CtaWorkTile {
                    request_idx: req_idx as u32,
                    kv_block_start: start_blk,
                    kv_block_count: count,
                    is_split_k,
                });
            }
        }
        Ok(())
    }

    /// Inspector-Executor `plan()` stage: builds the unified BSR page table and partitions
    /// long sequences into balanced `CtaWorkTile` chunks reusable across all attention layers.
    pub fn build_schedule_plan(
        &self,
        active_seq_ids: &[u64],
        max_blocks_per_cta: u32,
    ) -> Result<FlashInferSchedulePlan, KvCacheError> {
        let mut plan = FlashInferSchedulePlan::empty();
        self.build_schedule_plan_into(active_seq_ids, max_blocks_per_cta, &mut plan)?;
        Ok(plan)
    }

    /// Builds a one-sequence schedule limited to an already-reserved token
    /// prefix.  This is used by correctness-first prefill: each token is
    /// appended and attended against exactly its causal prefix instead of
    /// treating every prompt token as the final query of one request.
    pub fn build_prefix_schedule_plan(
        &self,
        seq_id: u64,
        prefix_tokens: u32,
        max_blocks_per_cta: u32,
    ) -> Result<FlashInferSchedulePlan, KvCacheError> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;
        if prefix_tokens == 0 || prefix_tokens > seq.total_tokens {
            return Err(KvCacheError::InvalidSequenceId(seq_id));
        }

        let blk_sz = self.gpu_allocator.block_size_tokens();
        let num_blocks = prefix_tokens.div_ceil(blk_sz) as usize;
        let max_blk_cta = max_blocks_per_cta.max(1);
        let block_count = num_blocks as u32;
        let eff_blk_cta = max_blk_cta.max(block_count.div_ceil(16));
        let is_split_k = u32::from(block_count > eff_blk_cta);
        let cta_work_tiles = (0..block_count)
            .step_by(eff_blk_cta as usize)
            .map(|start_blk| CtaWorkTile {
                request_idx: 0,
                kv_block_start: start_blk,
                kv_block_count: (block_count - start_blk).min(eff_blk_cta),
                is_split_k,
            })
            .collect();

        Ok(FlashInferSchedulePlan {
            bsr_layout: BsrKvLayout {
                page_indptr: vec![0, num_blocks as i32],
                page_indices: seq.logical_blocks[..num_blocks]
                    .iter()
                    .map(|&id| id as i32)
                    .collect(),
                last_page_len: vec![match prefix_tokens % blk_sz {
                    0 => blk_sz as i32,
                    rem => rem as i32,
                }],
            },
            cta_work_tiles,
            max_blocks_per_cta: max_blk_cta,
            layout_dedup: false,
        })
    }

    /// Builds a parallel 2D causal prefill layout for a single sequence.
    ///
    /// Unlike `build_prefix_schedule_plan` (which builds a plan for one prefix length),
    /// this builds a layout where every query token position has its own causal prefix.
    ///
    /// - `page_indptr[i]` = cumulative blocks needed for positions 0..i-1 (length M+1)
    /// - `page_indices` = all block IDs for the full sequence
    /// - `last_page_len[i]` = valid tokens in the last page for position i (causal clamp)
    ///
    /// This enables the `bsr_paged_gqa_prefill_stage1` kernel to process all M query
    /// tokens in a single GPU dispatch instead of M sequential dispatches.
    pub fn build_parallel_prefill_layout(
        &self,
        seq_id: u64,
        prefix_tokens: u32,
        num_tokens: u32,
        max_blocks_per_cta: u32,
    ) -> Result<FlashInferSchedulePlan, KvCacheError> {
        let blk_sz = self.gpu_allocator.block_size_tokens();
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;

        if num_tokens == 0 || prefix_tokens.saturating_add(num_tokens) > seq.total_tokens {
            return Err(KvCacheError::InvalidSequenceId(seq_id));
        }

        // The attention kernel treats each query as an independent BSR row.
        // Therefore page_indptr must point into a *concatenated* page_indices
        // array, not directly to logical-block counts. For a 16-token page,
        // query rows 0..2 are [block0], [block0], [block0], yielding [0,1,2,3].
        let mut page_indptr = Vec::with_capacity(num_tokens as usize + 1);
        let mut page_indices = Vec::new();
        page_indptr.push(0);
        for i in 0..num_tokens {
            let visible_tokens = prefix_tokens + i + 1;
            let blocks_needed = visible_tokens.div_ceil(blk_sz) as usize;
            page_indices.extend(
                seq.logical_blocks[..blocks_needed]
                    .iter()
                    .map(|&id| id as i32),
            );
            page_indptr.push(page_indices.len() as i32);
        }

        let last_page_len = (0..num_tokens)
            .map(|i| (((prefix_tokens + i) % blk_sz) + 1) as i32)
            .collect();

        let cta_work_tiles = (0..num_tokens)
            .map(|i| {
                let blocks_for_pos = (prefix_tokens + i + 1).div_ceil(blk_sz);
                CtaWorkTile {
                    request_idx: 0,
                    kv_block_start: 0,
                    kv_block_count: blocks_for_pos,
                    is_split_k: u32::from(blocks_for_pos > max_blocks_per_cta),
                }
            })
            .collect();

        Ok(FlashInferSchedulePlan {
            bsr_layout: BsrKvLayout {
                page_indptr,
                page_indices,
                last_page_len,
            },
            cta_work_tiles,
            max_blocks_per_cta,
            layout_dedup: false,
        })
    }

    /// Builds a flat, deduplicated BSR layout where `page_indices` contains each
    /// physical KV block ID strictly once for the sequence without M-row duplication.
    pub fn build_deduplicated_prefill_layout(
        &self,
        seq_id: u64,
        prefix_tokens: u32,
        num_tokens: u32,
        max_blocks_per_cta: u32,
    ) -> Result<FlashInferSchedulePlan, KvCacheError> {
        let blk_sz = self.gpu_allocator.block_size_tokens();
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or(KvCacheError::InvalidSequenceId(seq_id))?;

        if num_tokens == 0 || prefix_tokens.saturating_add(num_tokens) > seq.total_tokens {
            return Err(KvCacheError::InvalidSequenceId(seq_id));
        }

        let max_visible_tokens = prefix_tokens + num_tokens;
        let max_blocks_needed =
            (max_visible_tokens.div_ceil(blk_sz) as usize).min(seq.logical_blocks.len());

        // Deduplicated: page_indices contains physical block IDs strictly once [0..max_blocks_needed]
        let page_indices: Vec<i32> = seq.logical_blocks[..max_blocks_needed]
            .iter()
            .map(|&id| id as i32)
            .collect();

        // page_indptr has M rows, each pointing from 0 to blocks_needed
        let mut page_indptr = Vec::with_capacity(num_tokens as usize + 1);
        page_indptr.push(0);
        for i in 0..num_tokens {
            let visible_tokens = prefix_tokens + i + 1;
            let blocks_needed = visible_tokens.div_ceil(blk_sz) as i32;
            page_indptr.push(blocks_needed);
        }

        let last_page_len = (0..num_tokens)
            .map(|i| (((prefix_tokens + i) % blk_sz) + 1) as i32)
            .collect();

        let cta_work_tiles = (0..num_tokens)
            .map(|i| {
                let blocks_for_pos = (prefix_tokens + i + 1).div_ceil(blk_sz);
                CtaWorkTile {
                    request_idx: 0,
                    kv_block_start: 0,
                    kv_block_count: blocks_for_pos,
                    is_split_k: u32::from(blocks_for_pos > max_blocks_per_cta),
                }
            })
            .collect();

        Ok(FlashInferSchedulePlan {
            bsr_layout: BsrKvLayout {
                page_indptr,
                page_indices,
                last_page_len,
            },
            cta_work_tiles,
            max_blocks_per_cta,
            layout_dedup: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_allocator_basics() {
        let mut alloc = BlockAllocator::new("GPU", 8, 16);
        assert_eq!(alloc.num_free_blocks(), 8);

        let b0 = alloc.allocate_block().unwrap();
        assert_eq!(alloc.num_free_blocks(), 7);
        assert_eq!(alloc.ref_count(b0).unwrap(), 1);

        alloc.inc_ref(b0).unwrap();
        assert_eq!(alloc.ref_count(b0).unwrap(), 2);

        // First free decrements but doesn't return to pool
        assert!(!alloc.free_block(b0).unwrap());
        assert_eq!(alloc.num_free_blocks(), 7);

        // Second free returns to pool
        assert!(alloc.free_block(b0).unwrap());
        assert_eq!(alloc.num_free_blocks(), 8);
    }

    #[test]
    fn test_radix_prefix_sharing_and_cow_fork() {
        let mut mgr = PagedKvCacheManager::new(64, 32, 4); // 4 tokens per block
        let prompt1: Vec<u32> = (1..=10).collect(); // 10 tokens -> 3 blocks (2 full + 1 partial with 2 tokens)

        let matched = mgr.allocate_sequence(101, &prompt1).unwrap();
        assert_eq!(matched, 0);
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 61);
        mgr.commit_computed_prefix(101, &prompt1, prompt1.len())
            .unwrap();

        // Second request shares the first 8 tokens (2 full blocks)
        let prompt2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 99, 100];
        let matched2 = mgr.allocate_sequence(102, &prompt2).unwrap();
        assert_eq!(matched2, 8);
        // Only 1 new block allocated for the suffix [99, 100]!
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 60);

        // Fork sequence 101 into beam candidate 103 and trigger Copy-on-Write on append
        mgr.fork_sequence(101, 103).unwrap();
        let (_blk, cow) = mgr.append_token_slot(103).unwrap();
        assert!(cow.is_some());
    }

    #[test]
    fn test_parallel_prefill_layout_has_one_causal_bsr_row_per_query() {
        let mut mgr = PagedKvCacheManager::new(16, 8, 4);
        mgr.allocate_sequence(7, &[10, 11, 12, 13, 14, 15]).unwrap();

        // Queries at absolute positions 2, 3, 4 see 3, 4, and 5 tokens.
        // With four-token pages their BSR rows are [block0], [block0],
        // [block0, block1], represented by concatenated page indices.
        let plan = mgr.build_parallel_prefill_layout(7, 2, 3, 8).unwrap();
        assert_eq!(plan.bsr_layout.page_indptr, vec![0, 1, 2, 4]);
        assert_eq!(plan.bsr_layout.page_indices, vec![0, 0, 0, 1]);
        assert_eq!(plan.bsr_layout.last_page_len, vec![3, 4, 1]);
    }

    #[test]
    fn test_deduplicated_prefill_layout_has_no_duplicate_blocks() {
        let mut mgr = PagedKvCacheManager::new(16, 8, 4);
        mgr.allocate_sequence(7, &[10, 11, 12, 13, 14, 15]).unwrap();

        // In deduplicated layout, page_indices contains strictly unique blocks [0, 1] without M-row repetition!
        let plan = mgr.build_deduplicated_prefill_layout(7, 2, 3, 8).unwrap();
        assert_eq!(plan.bsr_layout.page_indices, vec![0, 1]);
        assert_eq!(plan.bsr_layout.page_indptr, vec![0, 1, 1, 2]);
        assert_eq!(plan.bsr_layout.last_page_len, vec![3, 4, 1]);
    }

    #[test]
    fn test_flashinfer_bsr_and_load_balanced_cta_plan() {
        let mut mgr = PagedKvCacheManager::new(128, 32, 16);
        let short_prompt: Vec<u32> = (0..20).collect(); // 2 blocks
        let long_prompt: Vec<u32> = (0..100).collect(); // 7 blocks

        mgr.allocate_sequence(1, &short_prompt).unwrap();
        mgr.allocate_sequence(2, &long_prompt).unwrap();

        // Cap each CTA at 3 KV blocks so seq 2 splits across 3 CTAs
        let plan = mgr.build_schedule_plan(&[1, 2], 3).unwrap();
        assert_eq!(plan.bsr_layout.page_indptr, vec![0, 2, 9]);
        assert_eq!(plan.bsr_layout.last_page_len, vec![4, 4]);
        // Seq 1 = 1 CTA tile (2 blocks); Seq 2 = 3 CTA tiles (3 + 3 + 1 blocks) -> 4 total tiles
        assert_eq!(plan.cta_work_tiles.len(), 4);
        assert_eq!(plan.cta_work_tiles[0].is_split_k, 0);
        assert_eq!(plan.cta_work_tiles[1].is_split_k, 1);
    }

    #[test]
    fn test_sequence_lifecycle() {
        let mut mgr = PagedKvCacheManager::new(32, 16, 8);
        let prompt: Vec<u32> = (0..24).collect(); // 3 blocks

        mgr.allocate_sequence(1, &prompt).unwrap();
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 29);

        // Append tokens to grow into a 4th block
        for _ in 0..8 {
            mgr.append_token_slot(1).unwrap();
        }

        // Free sequence returns all blocks
        mgr.free_sequence(1).unwrap();
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 32);
    }

    #[test]
    fn test_prefix_schedule_exposes_only_causal_kv_pages() {
        let mut mgr = PagedKvCacheManager::new(16, 8, 4);
        mgr.allocate_sequence(55, &[1, 2, 3, 4, 5, 6, 7]).unwrap();

        let at_third_token = mgr.build_prefix_schedule_plan(55, 3, 8).unwrap();
        assert_eq!(at_third_token.bsr_layout.page_indptr, vec![0, 1]);
        assert_eq!(at_third_token.bsr_layout.last_page_len, vec![3]);
        assert_eq!(at_third_token.cta_work_tiles.len(), 1);

        let at_fifth_token = mgr.build_prefix_schedule_plan(55, 5, 8).unwrap();
        assert_eq!(at_fifth_token.bsr_layout.page_indptr, vec![0, 2]);
        assert_eq!(at_fifth_token.bsr_layout.last_page_len, vec![1]);
        assert_eq!(at_fifth_token.cta_work_tiles[0].kv_block_count, 2);
    }

    #[test]
    fn test_radix_cache_generation_check_prevents_uaf_aliasing() {
        let mut mgr = PagedKvCacheManager::new(4, 0, 4); // 4 blocks total, 4 tokens per block
        let prompt_req1 = vec![1, 2, 3, 4, 5, 6, 7, 8]; // 2 full blocks (tokens 1..=8)

        // Request 1 allocates blocks 0 and 1
        let matched1 = mgr.allocate_sequence(1, &prompt_req1).unwrap();
        assert_eq!(matched1, 0);

        // Request 1 completes and is freed. Blocks 0 and 1 are returned to free list.
        mgr.free_sequence(1).unwrap();
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 4);

        // Request 2 arrives with completely different tokens and re-allocates blocks
        // (now with incremented generation).
        let prompt_req2 = vec![101, 102, 103, 104, 105, 106, 107, 108];
        let matched2 = mgr.allocate_sequence(2, &prompt_req2).unwrap();
        assert_eq!(matched2, 0);

        // Request 3 arrives with request 1's tokens [1..=8].
        // Because physical blocks 0 and 1 have been reallocated and their generation incremented,
        // the Radix tree MUST NOT hit stale blocks (preventing Use-After-Free aliasing).
        let prompt_req3 = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let matched3 = mgr.allocate_sequence(3, &prompt_req3).unwrap();
        assert_eq!(
            matched3, 0,
            "Reallocated physical blocks must NOT be aliased by stale radix cache nodes!"
        );
    }

    #[test]
    fn test_radix_cross_turn_reuse_after_free_sequence() {
        let mut mgr = PagedKvCacheManager::new(16, 0, 4); // 16 blocks, 4 tokens/block
        let prompt_n: Vec<u32> = (1..=32).collect(); // N = 32 tokens = 8 full blocks

        // Turn 1: cold allocate, compute full prompt, commit, then finish/free.
        assert_eq!(mgr.allocate_sequence(1, &prompt_n).unwrap(), 0);
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 8);
        mgr.commit_computed_prefix(1, &prompt_n, prompt_n.len())
            .unwrap();
        mgr.free_sequence(1).unwrap();

        // Blocks stay resident in the evictable LRU pool instead of returning to free_list.
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 8);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 8);
        assert_eq!(mgr.gpu_allocator.num_available_blocks(), 16);

        // Turn 2: exact N-token replay MUST leave the last block (4 tokens) private (`N - blk_sz`).
        let matched_replay = mgr.allocate_sequence(2, &prompt_n).unwrap();
        assert_eq!(matched_replay, 28);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 1); // block 7 still resident
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 7); // 1 new private tail block allocated
        mgr.commit_computed_prefix(2, &prompt_n, prompt_n.len())
            .unwrap();
        mgr.free_sequence(2).unwrap();
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 8);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 8);

        // Turn 3: +8 token append skips ALL N=32 tokens (`8` full blocks).
        let mut prompt_append: Vec<u32> = prompt_n.clone();
        prompt_append.extend(101..=108);
        let matched_append = mgr.allocate_sequence(3, &prompt_append).unwrap();
        assert_eq!(matched_append, 32);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 0);
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 6); // 2 new blocks for 8 suffix tokens
        mgr.commit_computed_prefix(3, &prompt_append, prompt_append.len())
            .unwrap();
        mgr.free_sequence(3).unwrap();
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 10);

        // Turn 4: +1 token beyond N (33 tokens) matches all 32 tokens, leaving 1 token private.
        let mut prompt_plus1 = prompt_n;
        prompt_plus1.push(999);
        assert_eq!(mgr.allocate_sequence(4, &prompt_plus1).unwrap(), 32);
    }

    #[test]
    fn test_radix_lru_leaf_eviction_and_uaf_defense() {
        let mut mgr = PagedKvCacheManager::new(6, 0, 4); // 6 blocks total, 4 tokens/block

        // Prompt A: [1..=12] (3 blocks: A0 -> A1 -> A2)
        let prompt_a: Vec<u32> = (1..=12).collect();
        assert_eq!(mgr.allocate_sequence(1, &prompt_a).unwrap(), 0);
        mgr.commit_computed_prefix(1, &prompt_a, prompt_a.len())
            .unwrap();
        mgr.free_sequence(1).unwrap();

        // Prompt B: [1..=8, 201..=204] (shares A0, A1; adds leaf B2)
        let prompt_b: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 201, 202, 203, 204];
        assert_eq!(mgr.allocate_sequence(2, &prompt_b).unwrap(), 8);
        mgr.commit_computed_prefix(2, &prompt_b, prompt_b.len())
            .unwrap();
        mgr.free_sequence(2).unwrap();
        // Currently: free_list = 2 blocks, evictable_blocks = 4 blocks (A0, A1, A2, B2).
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 2);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 4);
        assert_eq!(mgr.gpu_allocator.num_available_blocks(), 6);

        // Touch Prompt A (with +1 so A2 is matched too) -> refreshes A2's LRU tick so B2 is now oldest leaf!
        let mut touch_a = prompt_a.clone();
        touch_a.push(777);
        assert_eq!(mgr.allocate_sequence(3, &touch_a).unwrap(), 12);
        mgr.free_sequence(3).unwrap();

        // Prompt C needs 3 blocks ([301..=312]): 2 from free_list + 1 evicted from Radix!
        // Because num_available_blocks() == 6 >= 3, no false OOM occurs; B2 (oldest leaf) is evicted.
        let prompt_c: Vec<u32> = (301..=312).collect();
        assert_eq!(mgr.allocate_sequence(4, &prompt_c).unwrap(), 0);
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 0);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 3); // A0, A1, A2 still cached!
        assert_eq!(mgr.gpu_allocator.num_available_blocks(), 3);

        // Request exceeding num_available_blocks (3) MUST fail with OutOfBlocks and never evict ref_count > 0 blocks.
        let prompt_too_big: Vec<u32> = (401..=416).collect(); // needs 4 blocks
        assert!(matches!(
            mgr.allocate_sequence(5, &prompt_too_big),
            Err(KvCacheError::OutOfBlocks {
                requested: 4,
                available: 3,
                ..
            })
        ));
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 3);

        // Check Prompt B now only hits shared A0, A1 (8 tokens), NOT evicted B2 (generation incremented!).
        // First free Prompt C so 13-token probe_b has capacity to inspect whether B2 is still cached.
        mgr.free_sequence(4).unwrap();
        let mut probe_b = prompt_b.clone();
        probe_b.push(888);
        assert_eq!(mgr.allocate_sequence(6, &probe_b).unwrap(), 8);
        mgr.free_sequence(6).unwrap();

        // Re-verify A0, A1, A2 are still cached (12-token hit on 13-token probe_a) while B2 was LRU-evicted.
        let mut probe_a = prompt_a.clone();
        probe_a.push(999);
        assert_eq!(mgr.allocate_sequence(7, &probe_a).unwrap(), 12);
        mgr.free_sequence(7).unwrap();

        // Now allocate 4 blocks ([501..=516]) with 3 free + 3 evictable (A0, A1, A2):
        // consumes all 3 free + evicts A2 (leaf), leaving A0 and A1 intact.
        let prompt_d: Vec<u32> = (501..=516).collect();
        assert_eq!(mgr.allocate_sequence(8, &prompt_d).unwrap(), 0);
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 0);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 2);
        mgr.free_sequence(8).unwrap();
        assert_eq!(mgr.allocate_sequence(9, &probe_a).unwrap(), 8);
    }

    #[test]
    fn test_radix_uncommitted_aborted_request_never_pollutes_cache() {
        let mut mgr = PagedKvCacheManager::new(8, 0, 4);
        let prompt: Vec<u32> = (1..=16).collect();

        // Allocate without calling commit_computed_prefix (simulates abort before GPU prefill runs).
        assert_eq!(mgr.allocate_sequence(1, &prompt).unwrap(), 0);
        mgr.free_sequence(1).unwrap();

        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 8);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 0);

        let mut replay = prompt;
        replay.push(99);
        assert_eq!(mgr.allocate_sequence(2, &replay).unwrap(), 0);
    }

    #[test]
    fn test_radix_cow_guard_on_pinned_block_and_shared_first_token() {
        let mut mgr = PagedKvCacheManager::new(16, 0, 4);

        // Two prompts starting with the SAME token `1` in block 0 must both cache cleanly.
        let p1 = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p2 = vec![1, 9, 10, 11, 12, 13, 14, 15];
        assert_eq!(mgr.allocate_sequence(1, &p1).unwrap(), 0);
        mgr.commit_computed_prefix(1, &p1, p1.len()).unwrap();
        mgr.free_sequence(1).unwrap();

        assert_eq!(mgr.allocate_sequence(2, &p2).unwrap(), 0);
        mgr.commit_computed_prefix(2, &p2, p2.len()).unwrap();
        mgr.free_sequence(2).unwrap();

        let mut p1_ext = p1;
        p1_ext.push(100);
        let mut p2_ext = p2;
        p2_ext.push(200);
        assert_eq!(mgr.allocate_sequence(3, &p1_ext).unwrap(), 8);
        assert_eq!(mgr.allocate_sequence(4, &p2_ext).unwrap(), 8);
        mgr.free_sequence(3).unwrap();
        mgr.free_sequence(4).unwrap();

        // Copy-on-Write guard: if a sequence rolls back into a Radix-pinned block and appends,
        // `append_token_slot` must CoW-copy instead of mutating the pinned block in place.
        let p_short = vec![50, 51, 52, 53, 54]; // 5 tokens (block 0 full, block 1 partial)
        assert_eq!(mgr.allocate_sequence(5, &p_short).unwrap(), 0);
        mgr.commit_computed_prefix(5, &p_short, 4).unwrap();
        mgr.rollback_sequence(5, 3).unwrap(); // rolls back into pinned block 0!
        let (new_blk, cow) = mgr.append_token_slot(5).unwrap();
        assert!(
            cow.is_some(),
            "Appending into a Radix-pinned block must trigger Copy-on-Write"
        );
        let (old_blk, fresh_blk) = cow.unwrap();
        assert_eq!(new_blk, fresh_blk);
        assert_ne!(old_blk, fresh_blk);
        assert!(mgr.gpu_allocator.is_pinned(old_blk).unwrap());
        assert!(!mgr.gpu_allocator.is_pinned(fresh_blk).unwrap());
    }

    #[test]
    fn test_ram_matched_full_blocks_commit_returning_new_and_guarded_restore() {
        let mut mgr = PagedKvCacheManager::new(4, 0, 4); // 4 total blocks, 4 tok/blk
        let p_a: Vec<u32> = (1..=8).collect(); // 2 blocks: [1..=4, 5..=8]
        let p_b: Vec<u32> = (101..=108).collect(); // 2 blocks: [101..=104, 105..=108]

        assert_eq!(mgr.allocate_sequence(1, &p_a).unwrap(), 0);
        let committed_a = mgr
            .commit_computed_prefix_returning_new(1, &p_a, p_a.len())
            .unwrap();
        assert_eq!(committed_a.len(), 2);
        mgr.free_sequence(1).unwrap();

        assert_eq!(mgr.allocate_sequence(2, &p_b).unwrap(), 0);
        let committed_b = mgr
            .commit_computed_prefix_returning_new(2, &p_b, p_b.len())
            .unwrap();
        assert_eq!(committed_b.len(), 2);
        mgr.free_sequence(2).unwrap();

        // free_list is now EMPTY (0 free, 4 evictable)!
        assert_eq!(mgr.gpu_allocator.num_free_blocks(), 0);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 4);

        // Extended prompt shares p_a's 2 blocks in RAM + restores block 2 from SSD + 1 tail token
        let mut p_ext = p_a.clone();
        p_ext.extend([9, 10, 11, 12, 13]); // 13 tokens -> 2 RAM blocks + 1 SSD block + 1 tail block
        assert_eq!(mgr.ram_matched_full_blocks(&p_ext), 2);
        assert_eq!(mgr.gpu_allocator.num_evictable_blocks(), 4);

        // Guardrail 1: Pin existing RAM prefix blocks BEFORE allocating SSD blocks
        let (mut pinned_guards, _) = mgr
            .radix_cache
            .match_prefix(&p_ext, &mut mgr.gpu_allocator)
            .unwrap();
        assert_eq!(pinned_guards.len(), 2);

        // Allocate SSD block 2 via allocate_block_or_evict: MUST evict p_b, NOT p_a!
        let restored_blk = mgr.allocate_block_or_evict().unwrap();
        pinned_guards.push(restored_blk);
        let h2 = crate::ssd_cache::compute_prefix_hashes(&p_ext[..12], 4)[2];
        mgr.insert_restored_prefix_block(&p_ext[..12], restored_blk, h2)
            .unwrap();

        // Sequence admission now matches all 3 blocks (12 tokens) and allocates 1 tail block
        let matched = mgr.allocate_sequence(3, &p_ext).unwrap();
        assert_eq!(matched, 12);
        for guard_blk in pinned_guards {
            let _ = mgr.gpu_allocator.free_block(guard_blk).unwrap();
        }
        // Committing computed prefix returns ONLY the newly computed tail block (none, since 13 % 4 != 0)
        // or 0 for already-indexed prefix blocks!
        let newly = mgr
            .commit_computed_prefix_returning_new(3, &p_ext, p_ext.len())
            .unwrap();
        assert!(newly.is_empty());
        mgr.free_sequence(3).unwrap();
    }

    #[test]
    fn test_recurrent_snapshot_allocator_zero_and_bounded_pool() {
        let mut zero_alloc = RecurrentSnapshotAllocator::new(0);
        assert_eq!(zero_alloc.total_slots(), 0);
        assert_eq!(zero_alloc.num_free_slots(), 0);
        assert_eq!(zero_alloc.allocate_slot(), None);
        assert!(!zero_alloc.free_slot(0));

        let default_mgr = PagedKvCacheManager::new(8, 0, 4);
        assert_eq!(default_mgr.recurrent_allocator.total_slots(), 0);
        assert_eq!(default_mgr.recurrent_allocator.num_free_slots(), 0);
        assert_eq!(
            default_mgr.lookup_prefix_recurrent_slot(&[1, 2, 3, 4, 5]),
            None
        );

        let mut alloc = RecurrentSnapshotAllocator::new(3);
        assert_eq!(alloc.num_free_slots(), 3);
        let s0 = alloc.allocate_slot().unwrap();
        let s1 = alloc.allocate_slot().unwrap();
        let s2 = alloc.allocate_slot().unwrap();
        assert_eq!(alloc.allocate_slot(), None);
        assert_eq!(alloc.num_free_slots(), 0);
        assert_ne!(s0, s1);
        assert_ne!(s1, s2);

        assert!(alloc.free_slot(s1));
        assert!(!alloc.free_slot(s1), "double-free must be ignored safely");
        assert!(!alloc.free_slot(99), "out-of-range free must be ignored");
        assert_eq!(alloc.num_free_slots(), 1);
        assert_eq!(alloc.allocate_slot(), Some(s1));
    }

    #[test]
    fn test_radix_recurrent_snapshot_attach_lookup_replace_and_evict_no_leaks() {
        let mut mgr = PagedKvCacheManager::new_with_recurrent_slots(6, 0, 4, 3);
        assert_eq!(mgr.recurrent_allocator.num_free_slots(), 3);

        // Prompt A: 12 tokens -> 3 blocks ([1..=4], [5..=8], [9..=12])
        let prompt_a: Vec<u32> = (1..=12).collect();
        assert_eq!(mgr.allocate_sequence(1, &prompt_a).unwrap(), 0);
        mgr.commit_computed_prefix(1, &prompt_a, prompt_a.len())
            .unwrap();
        mgr.free_sequence(1).unwrap();

        let slot_a1 = mgr.recurrent_allocator.allocate_slot().unwrap();
        let slot_a2 = mgr.recurrent_allocator.allocate_slot().unwrap();
        mgr.attach_recurrent_snapshot_slot(&prompt_a[..8], slot_a1)
            .unwrap();
        mgr.attach_recurrent_snapshot_slot(&prompt_a, slot_a2)
            .unwrap();
        assert_eq!(mgr.recurrent_allocator.num_free_slots(), 1);

        // Appended query (13 tokens) looks up deepest snapshot at token 12
        let mut query_ext = prompt_a.clone();
        query_ext.push(99);
        assert_eq!(
            mgr.lookup_prefix_recurrent_slot(&query_ext),
            Some((12, slot_a2))
        );

        // Exact 12-token replay keeps final block private -> matches snapshot at token 8
        assert_eq!(
            mgr.lookup_prefix_recurrent_slot(&prompt_a),
            Some((8, slot_a1))
        );

        // Replace slot on [1..=12] with newly allocated slot_a3 -> slot_a2 automatically freed!
        let slot_a3 = mgr.recurrent_allocator.allocate_slot().unwrap();
        assert_eq!(mgr.recurrent_allocator.num_free_slots(), 0);
        mgr.attach_recurrent_snapshot_slot(&prompt_a, slot_a3)
            .unwrap();
        assert_eq!(mgr.recurrent_allocator.num_free_slots(), 1);
        assert_eq!(
            mgr.lookup_prefix_recurrent_slot(&query_ext),
            Some((12, slot_a3))
        );

        // Attaching unallocated/invalid slot or unaligned prefix fails closed
        assert!(matches!(
            mgr.attach_recurrent_snapshot_slot(&prompt_a[..5], slot_a3),
            Err(KvCacheError::InvalidSnapshotSlot(_))
        ));
        assert!(matches!(
            mgr.attach_recurrent_snapshot_slot(&prompt_a, 99),
            Err(KvCacheError::InvalidSnapshotSlot(99))
        ));

        // Allocate Prompt B (24 tokens = all 6 blocks): evicts A's leaf AND ancestors -> zero slot leaks!
        let prompt_b: Vec<u32> = (101..=124).collect();
        assert_eq!(mgr.allocate_sequence(2, &prompt_b).unwrap(), 0);
        assert_eq!(
            mgr.recurrent_allocator.num_free_slots(),
            3,
            "LRU eviction of Radix nodes must return all attached recurrent snapshot slots"
        );
        assert_eq!(mgr.lookup_prefix_recurrent_slot(&query_ext), None);
        mgr.free_sequence(2).unwrap();
    }
}
